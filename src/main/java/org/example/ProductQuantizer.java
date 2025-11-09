package org.example;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

// Implement k-means clustering for a single subspace
// a method that takes sub-vectors from one subspace across all vectors and returns 256 centroids.
public class ProductQuantizer {
    private static final int NUM_CENTROIDS = 256;
    private static final int MAX_ITERATIONS = 100;

    /**
     * Computes approximate distance between query and an encoded vector
     * @param encodedVector - encoded vector (centroid IDs), shape: [M]
     * @param distanceTable - precomputed distance table, shape: [M][256]
     * @return approximate distance
     */
    public static float computeApproximateDistance(byte[] encodedVector, float[][] distanceTable) {
        float distance = 0;
        int M = encodedVector.length;

        // Sum up distances using the encoded centroid IDs
        for (int s = 0; s < M; s++) {
            int centroidId = encodedVector[s] & 0xFF; // Convert byte to unsigned int (0-255)
            distance += distanceTable[s][centroidId];
        }

        return distance;
    }

    /**
     * Builds a distance table for a query vector
     * @param queryVector - the query vector, shape: [totalDimensions]
     * @param codebooks - trained codebooks, shape: [M][256][subspaceDim]
     * @param M - number of subspaces
     * @return distanceTable - shape: [M][256]
     */
    public static float[][] buildDistanceTable(float[] queryVector, float[][][] codebooks, int M) {
        int totalDim = queryVector.length;
        int subspaceDim = totalDim / M;

        float[][] distanceTable = new float[M][NUM_CENTROIDS];

        // For each subspace
        for (int s = 0; s < M; s++) {
            // Extract query's sub-vector for this subspace
            float[] querySubVector = new float[subspaceDim];
            int startDim = s * subspaceDim;

            for (int d = 0; d < subspaceDim; d++) {
                querySubVector[d] = queryVector[startDim + d];
            }

            // Compute distance to all 256 centroids in this subspace
            for (int c = 0; c < NUM_CENTROIDS; c++) {
                distanceTable[s][c] = euclideanDistance(querySubVector, codebooks[s][c]);
            }
        }

        return distanceTable;
    }

    /**
     * Encodes a single vector using trained codebooks
     * @param vector - the vector to encode, shape: [totalDimensions]
     * @param codebooks - trained codebooks, shape: [M][256][subspaceDim]
     * @param M - number of subspaces
     * @return encoded - array of centroid IDs, shape: [M]
     */
    public static byte[] encodeVector(float[] vector, float[][][] codebooks, int M) {
        int totalDim = vector.length;
        int subspaceDim = totalDim / M;

        byte[] encoded = new byte[M];

        // For each subspace
        for (int s = 0; s < M; s++) {
            // Extract sub-vector for this subspace
            float[] subVector = new float[subspaceDim];
            int startDim = s * subspaceDim;

            for (int d = 0; d < subspaceDim; d++) {
                subVector[d] = vector[startDim + d];
            }

            // Find nearest centroid in this subspace's codebook
            float minDistance = Float.MAX_VALUE;
            int nearestCentroid = 0;

            for (int c = 0; c < NUM_CENTROIDS; c++) {
                float distance = euclideanDistance(subVector, codebooks[s][c]);
                if (distance < minDistance) {
                    minDistance = distance;
                    nearestCentroid = c;
                }
            }

            // Store centroid ID (0-255 fits in a byte)
            encoded[s] = (byte) nearestCentroid;
        }

        return encoded;
    }

    /**
     * Trains all M codebooks for Product Quantization
     * @param vectors - original vectors, shape: [numVectors][totalDimensions]
     * @param M - number of subspaces
     * @return codebooks - shape: [M][256][subspaceDim]
     */
    public static float[][][] trainAllCodebooks(float[][] vectors, int M) {
        int numVectors = vectors.length;
        int totalDim = vectors[0].length;
        int subspaceDim = totalDim / M;

        float[][][] codebooks = new float[M][NUM_CENTROIDS][subspaceDim];

        // Loop through each subspace
        for (int s = 0; s < M; s++) {
            // Extract sub-vectors for this subspace from all vectors
            float[][] subVectors = new float[numVectors][subspaceDim];

            int startDim = s * subspaceDim;

            for (int i = 0; i < numVectors; i++) {
                for (int d = 0; d < subspaceDim; d++) {
                    subVectors[i][d] = vectors[i][startDim + d];
                }
            }

            // Train codebook for this subspace
            codebooks[s] = trainCodebook(subVectors, subspaceDim);

            System.out.println("Trained codebook for subspace " + s);
        }

        return codebooks;
    }

    /** Performs k-means clustering on sub-vectors from a single subspace
    * @param subVectors - array where each row is a sub-vector from one original vector
    *              shape: [numVectors][subspaceDimensions]
    * @param subspaceDim - dimensionality  of each sub-vector
    * @return centroids - shape: [256][subspaceDim] */
    public static float[][] trainCodebook(float[][] subVectors, int subspaceDim) {
        // TODO: implementation comes here
        int numVectors = subVectors.length;
        // initialize centroids (pick 256 random sub vectors)
        float[][] centroids = new float[NUM_CENTROIDS][subspaceDim];
        Random random = new Random();

        for (int i = 0; i < NUM_CENTROIDS; i++) {
            int randomIndex = random.nextInt(numVectors);
            centroids[i] = subVectors[randomIndex].clone();
        }

        int [] assignments = new int[numVectors];
        for (int iter = 0; iter < MAX_ITERATIONS; iter++) {
            for (int i = 0; i < numVectors; i++) {
                float minDistance = Float.MAX_VALUE;
                int nearestCentroid = 0;
                // Check distance to all centroids
                for (int j = 0; j < NUM_CENTROIDS; j++) {
                    float distance = euclideanDistance(subVectors[i], centroids[j]);
                    if (distance < minDistance) {
                        minDistance = distance;
                        nearestCentroid = j;  // Remember which centroid was closest
                    }
                }
                assignments[i] = nearestCentroid;  // Store the centroid index
            }
            // UPDATE STEP: recalculate each centroid
            for (int c = 0; c < NUM_CENTROIDS; c++) {
                float[] newCentroid = new float[subspaceDim];
                int count = 0;

                // Sum all vectors assigned to centroid c
                for (int i = 0; i < numVectors; i++) {
                    if (assignments[i] == c) {
                        for (int d = 0; d < subspaceDim; d++) {
                            newCentroid[d] += subVectors[i][d];
                        }
                        count++;
                    }
                }

                // Calculate mean (if any vectors were assigned)
                if (count > 0) {
                    for (int d = 0; d < subspaceDim; d++) {
                        newCentroid[d] /= count;
                    }
                    centroids[c] = newCentroid;
                }
            }
        }
        return centroids;
    }

    public static float euclideanDistance(float[] vec1, float[] vec2) {
        float sum = 0;
        for (int i = 0; i < vec1.length; i++) {
            float diff = vec1[i] - vec2[i];
            sum += diff * diff;
        }
        return (float) Math.sqrt(sum);
    }
}
