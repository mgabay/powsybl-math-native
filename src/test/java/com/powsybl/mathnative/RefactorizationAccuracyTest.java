/*
 * Copyright (c) 2026, Artelys (https://www.artelys.com)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 * SPDX-License-Identifier: MPL-2.0
 */
package com.powsybl.mathnative;

import com.powsybl.math.matrix.MatrixException;
import com.powsybl.math.matrix.SparseLUDecomposition;
import com.powsybl.math.matrix.SparseMatrix;
import org.junit.jupiter.api.Test;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Random;
import java.util.stream.IntStream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Accuracy of LU updates that reuse the pivot order of a previous factorization (KLU refactorization).
 *
 * <p>A refactorization keeps the pivot order chosen by the last full factorization, for other values. If a pivot of
 * that order becomes tiny relative to its column, the factors are inaccurate even though the matrix is well
 * conditioned. The tests update decompositions allowing refactorizations (with the default reciprocal pivot growth
 * threshold of powsybl-core) and check the accuracy of the solves against the new values.
 *
 * @author Michaël Gabay {@literal <michael.gabay at artelys.com>}
 */
class RefactorizationAccuracyTest {

    /**
     * Default absolute reciprocal pivot growth threshold of powsybl-core ({@code SparseLUDecomposition}).
     */
    private static final double RGROWTH_THRESHOLD = 1e-10;

    /**
     * Bound on the normwise backward error of a solve. A backward stable factorization gives errors of the order of the
     * unit roundoff (1.1e-16) times its pivot growth. On the IEEE 14-bus Jacobians below, full factorizations give at
     * most 1e-13 and kept refactorizations at most a few 1e-12 depending on the ordering (the guard allows a pivot
     * growth 10 times larger than the one of the factorization that chose the pivot order), whereas refactorizations
     * with a collapsed pivot give up to 1e-7.
     */
    private static final double MAX_BACKWARD_ERROR = 1e-11;

    private static final String JACOBIANS_RESOURCE = "/ieee14-bus4-loss-jacobians.txt";

    /**
     * Pattern of the 2x2 matrices below, whose values are given in column order: a00, a10, a01, a11.
     */
    private static final int[] AP2 = new int[] {0, 2, 4};
    private static final int[] AI2 = new int[] {0, 1, 0, 1};

    /**
     * [1e-4 1; 1 1]: KLU pivots on the off-diagonal entries (a00 is below the pivot tolerance 1e-3 times a10), with a
     * reciprocal pivot growth of 1.
     */
    private static final double[] G = new double[] {1e-4, 1.0, 1.0, 1.0};

    /**
     * [2e-3 1; 1 1]: KLU pivots on the diagonal entries, with a reciprocal pivot growth of 2e-3.
     */
    private static final double[] F = new double[] {2e-3, 1.0, 1.0, 1.0};

    static {
        // the native library is loaded by the SparseMatrix class
        new SparseMatrix(0, 0, new int[] {}, new int[] {}, new double[] {});
    }

    @Test
    void testRefactorizationWithVanishingPivot() {
        SparseLUDecomposition lu = new SparseLUDecomposition();
        String id = "testRefactorizationWithVanishingPivot";
        int[] ap = new int[] {0, 2, 4};
        int[] ai = new int[] {0, 1, 0, 1};
        // diagonally dominant matrix, so pivots are on the diagonal
        lu.init(id, ap, ai, new double[] {2.0, 1.0, 1.0, 2.0});
        try {
            // well conditioned matrix (condition number 2.6) whose first diagonal entry is tiny: with diagonal pivots
            // the reciprocal pivot growth is d, above the absolute threshold, but the factors lose about
            // log10(1 / d) digits
            double d = 1e-9;
            double rgrowth = lu.update(id, ap, ai, new double[] {d, 1.0, 1.0, 1.0}, RGROWTH_THRESHOLD);
            // the absolute threshold alone accepts this refactorization (the returned value is the reciprocal pivot
            // growth of the refactorization, even when it is rejected)
            assertTrue(rgrowth >= RGROWTH_THRESHOLD, "rgrowth " + rgrowth);

            // [d 1; 1 1] x = b: x0 = (b0 - b1) / (d - 1), x1 = b1 - x0
            double[] b = new double[] {3, 5};
            lu.solve(id, b, false);
            double x0 = 2 / (1 - d);
            assertArrayEquals(new double[] {x0, 5 - x0}, b, 1e-14);

            // the matrix is symmetric: same solution for the transposed system
            b = new double[] {3, 5};
            lu.solve(id, b, true);
            assertArrayEquals(new double[] {x0, 5 - x0}, b, 1e-14);
        } finally {
            lu.release(id);
        }
    }

    /**
     * Newton-Raphson sequence of the resource file. With the pivot order chosen for ax0 (reciprocal pivot growth
     * 8.2e-3), the refactorizations of ax1, ax2 and ax3 have a reciprocal pivot growth of 1.9e-3, 2.0e-5 and 1.6e-9.
     */
    @Test
    void testRefactorizationsOfIeee14Jacobians() throws IOException {
        Jacobians jacobians = Jacobians.read();
        SparseLUDecomposition lu = new SparseLUDecomposition();
        String id = "testRefactorizationsOfIeee14Jacobians";
        lu.init(id, jacobians.ap(), jacobians.ai(), jacobians.values().get(0));
        try {
            // ax1: the refactorization is kept. KLU would choose another pivot order for these values, so the solutions
            // differ in the last digits from the ones of a full factorization
            lu.update(id, jacobians.ap(), jacobians.ai(), jacobians.values().get(1), RGROWTH_THRESHOLD);
            double[][] x = solve(lu, id, jacobians.size());
            assertAccurate(jacobians, 1, x);
            double[][] xFull = solveWithFullFactorization(jacobians, 1);
            assertFalse(Arrays.equals(xFull[0], x[0]) && Arrays.equals(xFull[1], x[1]), "refactorization of ax1 not kept");

            // ax2: the refactorization is rejected, the decomposition is a full factorization of ax2
            lu.update(id, jacobians.ap(), jacobians.ai(), jacobians.values().get(2), RGROWTH_THRESHOLD);
            x = solve(lu, id, jacobians.size());
            xFull = solveWithFullFactorization(jacobians, 2);
            assertArrayEquals(xFull[0], x[0], 0.0, "refactorization of ax2 not rejected");
            assertArrayEquals(xFull[1], x[1], 0.0, "refactorization of ax2 not rejected");
            assertAccurate(jacobians, 2, x);

            // ax3: refactorized with the pivot order chosen for ax2
            lu.update(id, jacobians.ap(), jacobians.ai(), jacobians.values().get(3), RGROWTH_THRESHOLD);
            assertAccurate(jacobians, 3, solve(lu, id, jacobians.size()));
        } finally {
            lu.release(id);
        }
    }

    /**
     * With the pivots of G, the refactorization of [1 1; r 1] has a reciprocal pivot growth close to r, whereas a full
     * factorization uses the diagonal pivots: the refactorization is kept for r = 0.3 and rejected for r = 0.03.
     */
    @Test
    void testRelativeGuardRatio() {
        double referenceRgrowth = rgrowthOfFullFactorization(G);
        for (double r : new double[] {0.3, 0.03}) {
            SparseLUDecomposition lu = new SparseLUDecomposition();
            String id = "testRelativeGuardRatio";
            lu.init(id, AP2, AI2, G);
            try {
                double ratio = lu.update(id, AP2, AI2, new double[] {1.0, r, 1.0, 1.0}, RGROWTH_THRESHOLD) / referenceRgrowth;
                // ratios on both sides of 0.1, far from the other candidate values 1e-2 and 1
                assertTrue(r == 0.3 ? ratio > 0.2 && ratio < 0.8 : ratio > 0.02 && ratio < 0.05, "ratio " + ratio);
                assertEquals(r == 0.3, usesPivotsOfG(lu, id), "r = " + r);
            } finally {
                lu.release(id);
            }
        }
    }

    /**
     * The reference reciprocal pivot growth is the one of the last full factorization, whether it comes from an update
     * without refactorization or from a rejected refactorization.
     */
    @Test
    void testReferenceOfLastFullFactorization() {
        for (boolean allowRefactorization : new boolean[] {false, true}) {
            SparseLUDecomposition lu = new SparseLUDecomposition();
            String id = "testReferenceOfLastFullFactorization";
            lu.init(id, AP2, AI2, F);
            try {
                // refactorization with the same values: the reference, 2e-3, is used and kept
                lu.update(id, AP2, AI2, F, RGROWTH_THRESHOLD);
                // full factorization of G: requested, or because the refactorization with the diagonal pivots of F
                // has a reciprocal pivot growth of about 1e-4 (ratio 0.05)
                lu.update(id, AP2, AI2, G, allowRefactorization ? RGROWTH_THRESHOLD : 0);
                assertTrue(usesPivotsOfG(lu, id));
                // rejected against the reference of G (1), it would be kept against the one of F
                lu.update(id, AP2, AI2, new double[] {1.0, 0.03, 1.0, 1.0}, RGROWTH_THRESHOLD);
                assertFalse(usesPivotsOfG(lu, id), "allowRefactorization = " + allowRefactorization);
            } finally {
                lu.release(id);
            }
        }
    }

    /**
     * The reference reciprocal pivot growth is computed with the values of the last full factorization.
     */
    @Test
    void testReferenceWithValuesOfLastFullFactorization() {
        SparseLUDecomposition lu = new SparseLUDecomposition();
        String id = "testReferenceWithValuesOfLastFullFactorization";
        // G scaled by 1e-3: with these values and the factors of G, the reference would be 1e-3 instead of 1
        lu.init(id, AP2, AI2, new double[] {1e-7, 1e-3, 1e-3, 1e-3});
        try {
            lu.update(id, AP2, AI2, G, 0);
            lu.update(id, AP2, AI2, new double[] {1.0, 0.03, 1.0, 1.0}, RGROWTH_THRESHOLD);
            assertFalse(usesPivotsOfG(lu, id));
        } finally {
            lu.release(id);
        }
    }

    /**
     * A failed initialization (singular matrix) leaves no factorization: the next update factorizes from scratch.
     */
    @Test
    void testUpdateAfterFailedInit() {
        SparseLUDecomposition lu = new SparseLUDecomposition();
        String id = "testUpdateAfterFailedInit";
        assertThrows(MatrixException.class, () -> lu.init(id, AP2, AI2, new double[] {1.0, 1.0, 1.0, 1.0}));
        try {
            lu.update(id, AP2, AI2, new double[] {2.0, 1.0, 1.0, 2.0}, RGROWTH_THRESHOLD);
            double[] b = new double[] {3, 3};
            lu.solve(id, b, false);
            assertArrayEquals(new double[] {1, 1}, b, 1e-15);
        } finally {
            lu.release(id);
        }
    }

    /**
     * Same sequence with random symmetric permutations (P A P^T), so that KLU chooses other pivot orders: with the
     * default pivot tolerance, a large part of them do not survive the refactorizations.
     */
    @Test
    void testRefactorizationsOfPermutedIeee14Jacobians() throws IOException {
        Jacobians jacobians = Jacobians.read();
        Random random = new Random(0);
        List<String> errors = new ArrayList<>();
        for (int trial = 0; trial < 50; trial++) {
            Jacobians permuted = jacobians.permute(randomPermutation(jacobians.size(), random));
            SparseLUDecomposition lu = new SparseLUDecomposition();
            String id = "testRefactorizationsOfPermutedIeee14Jacobians" + trial;
            lu.init(id, permuted.ap(), permuted.ai(), permuted.values().get(0));
            try {
                for (int k = 1; k < permuted.values().size(); k++) {
                    double rgrowth = lu.update(id, permuted.ap(), permuted.ai(), permuted.values().get(k), RGROWTH_THRESHOLD);
                    String error = checkAccuracy(permuted, k, solve(lu, id, permuted.size()));
                    if (!error.isEmpty()) {
                        errors.add(String.format(Locale.ROOT, "trial %d, ax%d (rgrowth %.1e): %s", trial, k, rgrowth, error));
                    }
                }
            } finally {
                lu.release(id);
            }
        }
        assertTrue(errors.isEmpty(), errors.size() + " inaccurate updates: " + String.join("; ", errors));
    }

    /**
     * Reciprocal pivot growth of a full factorization of the given 2x2 values: the one of a refactorization with the
     * same values just after it.
     */
    private static double rgrowthOfFullFactorization(double[] values) {
        SparseLUDecomposition lu = new SparseLUDecomposition();
        String id = "rgrowthOfFullFactorization";
        lu.init(id, AP2, AI2, values);
        try {
            return lu.update(id, AP2, AI2, values, RGROWTH_THRESHOLD);
        } finally {
            lu.release(id);
        }
    }

    /**
     * Tells whether a 2x2 decomposition uses the off-diagonal pivots of G, from the reciprocal pivot growth of a
     * refactorization of G: 1 with these pivots, about 1e-4 with the diagonal ones. The decomposition is updated.
     */
    private static boolean usesPivotsOfG(SparseLUDecomposition lu, String id) {
        double rgrowth = lu.update(id, AP2, AI2, G, RGROWTH_THRESHOLD);
        assertTrue(rgrowth > 0.5 || rgrowth < 1e-3, "rgrowth " + rgrowth);
        return rgrowth > 0.5;
    }

    /**
     * Solutions of A x = b and A^T x = b with the current decomposition, for b = (1, 2, ..., n).
     */
    private static double[][] solve(SparseLUDecomposition lu, String id, int n) {
        double[][] x = new double[2][];
        for (int t = 0; t < 2; t++) {
            x[t] = IntStream.range(0, n).mapToDouble(i -> 1.0 + i).toArray();
            lu.solve(id, x[t], t == 1);
        }
        return x;
    }

    /**
     * Same as {@link #solve} with a full factorization of the k-th values.
     */
    private static double[][] solveWithFullFactorization(Jacobians jacobians, int k) {
        SparseLUDecomposition lu = new SparseLUDecomposition();
        String id = "fullFactorization";
        lu.init(id, jacobians.ap(), jacobians.ai(), jacobians.values().get(k));
        try {
            return solve(lu, id, jacobians.size());
        } finally {
            lu.release(id);
        }
    }

    private static void assertAccurate(Jacobians jacobians, int k, double[][] x) {
        String error = checkAccuracy(jacobians, k, x);
        assertTrue(error.isEmpty(), "ax" + k + ": " + error);
    }

    /**
     * Describes the solutions of {@link #solve} for the k-th values whose backward error is too large (empty if none).
     */
    private static String checkAccuracy(Jacobians jacobians, int k, double[][] x) {
        List<String> errors = new ArrayList<>();
        for (int t = 0; t < 2; t++) {
            double[] b = IntStream.range(0, jacobians.size()).mapToDouble(i -> 1.0 + i).toArray();
            double eta = backwardError(jacobians.ap(), jacobians.ai(), jacobians.values().get(k), x[t], b, t == 1);
            // written so that a NaN backward error is reported too
            if (!(eta <= MAX_BACKWARD_ERROR)) {
                errors.add(String.format(Locale.ROOT, "backward error %.1e (transpose %b)", eta, t == 1));
            }
        }
        return String.join(", ", errors);
    }

    /**
     * Normwise backward error of x as a solution of A x = b (or A^T x = b), A being square and in compressed sparse
     * column format: ||b - A x|| / (||A|| ||x|| + ||b||) in infinity norm.
     */
    private static double backwardError(int[] ap, int[] ai, double[] ax, double[] x, double[] b, boolean transpose) {
        int n = ap.length - 1;
        double[] r = b.clone();
        // absolute row sums of the operator, whose maximum is its infinity norm
        double[] rowSums = new double[n];
        for (int j = 0; j < n; j++) {
            for (int k = ap[j]; k < ap[j + 1]; k++) {
                int i = ai[k];
                if (transpose) {
                    r[j] -= ax[k] * x[i];
                    rowSums[j] += Math.abs(ax[k]);
                } else {
                    r[i] -= ax[k] * x[j];
                    rowSums[i] += Math.abs(ax[k]);
                }
            }
        }
        return infinityNorm(r) / (infinityNorm(rowSums) * infinityNorm(x) + infinityNorm(b));
    }

    private static double infinityNorm(double[] v) {
        double norm = 0;
        for (double vi : v) {
            norm = Math.max(norm, Math.abs(vi));
        }
        return norm;
    }

    private static int[] randomPermutation(int n, Random random) {
        int[] p = IntStream.range(0, n).toArray();
        for (int i = n - 1; i > 0; i--) {
            int j = random.nextInt(i + 1);
            int tmp = p[i];
            p[i] = p[j];
            p[j] = tmp;
        }
        return p;
    }

    /**
     * Square matrices with the same structure in compressed sparse column format: column start indices ap, row
     * indices ai, and the successive values ax0, ax1...
     */
    private record Jacobians(int[] ap, int[] ai, List<double[]> values) {

        int size() {
            return ap.length - 1;
        }

        /**
         * Reads the resource file: each array is a name followed by its values, '#' starts a comment line.
         */
        static Jacobians read() throws IOException {
            Map<String, List<String>> arrays = new HashMap<>();
            try (BufferedReader reader = new BufferedReader(new InputStreamReader(
                    Objects.requireNonNull(RefactorizationAccuracyTest.class.getResourceAsStream(JACOBIANS_RESOURCE)), StandardCharsets.UTF_8))) {
                List<String> current = null;
                String line;
                while ((line = reader.readLine()) != null) {
                    if (line.startsWith("#") || line.isBlank()) {
                        continue;
                    }
                    for (String token : line.trim().split("\\s+")) {
                        if (Character.isLetter(token.charAt(0))) {
                            current = new ArrayList<>();
                            arrays.put(token, current);
                        } else {
                            Objects.requireNonNull(current).add(token);
                        }
                    }
                }
            }
            List<double[]> values = new ArrayList<>();
            for (int k = 0; arrays.containsKey("ax" + k); k++) {
                values.add(arrays.get("ax" + k).stream().mapToDouble(Double::parseDouble).toArray());
            }
            return new Jacobians(arrays.get("ap").stream().mapToInt(Integer::parseInt).toArray(),
                    arrays.get("ai").stream().mapToInt(Integer::parseInt).toArray(),
                    values);
        }

        /**
         * Symmetric permutation B = P A P^T, with B(i, j) = A(p[i], p[j]), row indices sorted within columns.
         */
        Jacobians permute(int[] p) {
            int n = size();
            int[] pinv = new int[n];
            for (int i = 0; i < n; i++) {
                pinv[p[i]] = i;
            }
            int[] bp = new int[n + 1];
            int[] bi = new int[ai.length];
            List<double[]> bx = new ArrayList<>();
            values.forEach(ax -> bx.add(new double[ai.length]));
            for (int j = 0; j < n; j++) {
                // entries of the original column p[j], sorted by row in the permuted matrix
                int[] entries = IntStream.range(ap[p[j]], ap[p[j] + 1]).boxed()
                        .sorted(Comparator.comparingInt(k -> pinv[ai[k]]))
                        .mapToInt(Integer::intValue)
                        .toArray();
                for (int k = 0; k < entries.length; k++) {
                    bi[bp[j] + k] = pinv[ai[entries[k]]];
                    for (int v = 0; v < values.size(); v++) {
                        bx.get(v)[bp[j] + k] = values.get(v)[entries[k]];
                    }
                }
                bp[j + 1] = bp[j] + entries.length;
            }
            return new Jacobians(bp, bi, bx);
        }
    }
}
