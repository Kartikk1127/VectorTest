package org.example;

import java.util.Random;

public class Main {
    public static void main(String[] args) {
        System.out.println("=== Product Quantization Test ===\n");

        // Parameters
        int numVectors = 10000;
        int dimensions = 128;
        int M = 8; // 8 subspaces

        System.out.println("Generating " + numVectors + " random vectors with " + dimensions + " dimensions...");

        // Step 1: Generate random vectors
        float[][] vectors = generateRandomVectors(numVectors, dimensions);
        System.out.println("✓ Generated vectors\n");

        // Step 2: Train codebooks
        System.out.println("Training " + M + " codebooks (this may take a minute)...");
        long startTime = System.currentTimeMillis();
        float[][][] codebooks = ProductQuantizer.trainAllCodebooks(vectors, M);
        long trainTime = System.currentTimeMillis() - startTime;
        System.out.println("✓ Training completed in " + trainTime + "ms\n");

        // Step 3: Encode all vectors
        System.out.println("Encoding vectors...");
        startTime = System.currentTimeMillis();
        byte[][] encodedVectors = new byte[numVectors][];
        for (int i = 0; i < numVectors; i++) {
            encodedVectors[i] = ProductQuantizer.encodeVector(vectors[i], codebooks, M);
        }
        long encodeTime = System.currentTimeMillis() - startTime;
        System.out.println("✓ Encoded " + numVectors + " vectors in " + encodeTime + "ms\n");

        // Step 4: Memory savings
        int originalSize = numVectors * dimensions * 4; // 4 bytes per float
        int compressedSize = numVectors * M; // M bytes per vector
        float compressionRatio = (float) originalSize / compressedSize;
        System.out.println("Memory savings:");
        System.out.println("  Original size: " + (originalSize / 1024 / 1024) + " MB");
        System.out.println("  Compressed size: " + (compressedSize / 1024) + " KB");
        System.out.println("  Compression ratio: " + compressionRatio + "x\n");

        // Step 5: Query test
        System.out.println("Testing query performance...");
        float[] queryVector = generateRandomVectors(1, dimensions)[0];

        // Build distance table
        startTime = System.currentTimeMillis();
        float[][] distanceTable = ProductQuantizer.buildDistanceTable(queryVector, codebooks, M);
        long distTableTime = System.currentTimeMillis() - startTime;

        // Compute approximate distances to all vectors
        startTime = System.currentTimeMillis();
        float[] approxDistances = new float[numVectors];
        for (int i = 0; i < numVectors; i++) {
            approxDistances[i] = ProductQuantizer.computeApproximateDistance(encodedVectors[i], distanceTable);
        }
        long approxSearchTime = System.currentTimeMillis() - startTime;

        // Compute exact distances for comparison
        startTime = System.currentTimeMillis();
        float[] exactDistances = new float[numVectors];
        for (int i = 0; i < numVectors; i++) {
            exactDistances[i] = ProductQuantizer.euclideanDistance(queryVector, vectors[i]);
        }
        long exactSearchTime = System.currentTimeMillis() - startTime;

        System.out.println("✓ Built distance table in " + distTableTime + "ms");
        System.out.println("✓ Approximate search: " + approxSearchTime + "ms");
        System.out.println("✓ Exact search: " + exactSearchTime + "ms");
        System.out.println("  Speedup: " + ((float) exactSearchTime / approxSearchTime) + "x\n");

        // Step 6: Accuracy test - find top 10 nearest neighbors
        System.out.println("Accuracy test (Top-10 nearest neighbors):");
        int[] approxTop10 = findTopK(approxDistances, 10);
        int[] exactTop10 = findTopK(exactDistances, 10);

        int matches = 0;
        for (int i = 0; i < 10; i++) {
            for (int j = 0; j < 10; j++) {
                if (approxTop10[i] == exactTop10[j]) {
                    matches++;
                    break;
                }
            }
        }

        System.out.println("  Approximate top-10: " + java.util.Arrays.toString(approxTop10));
        System.out.println("  Exact top-10: " + java.util.Arrays.toString(exactTop10));
        System.out.println("  Recall@10: " + (matches * 10) + "%\n");

        System.out.println("=== Test Complete! ===");
    }

    // Helper: Generate random vectors
    private static float[][] generateRandomVectors(int count, int dimensions) {
        Random random = new Random(42); // Fixed seed for reproducibility
        float[][] vectors = new float[count][dimensions];
        for (int i = 0; i < count; i++) {
            for (int d = 0; d < dimensions; d++) {
                vectors[i][d] = random.nextFloat() * 2 - 1; // Range: -1 to 1
            }
        }
        return vectors;
    }

    // Helper: Find indices of K smallest values
    private static int[] findTopK(float[] distances, int k) {
        int[] indices = new int[distances.length];
        for (int i = 0; i < distances.length; i++) {
            indices[i] = i;
        }

        // Simple selection sort for top K
        for (int i = 0; i < k; i++) {
            for (int j = i + 1; j < distances.length; j++) {
                if (distances[indices[j]] < distances[indices[i]]) {
                    int temp = indices[i];
                    indices[i] = indices[j];
                    indices[j] = temp;
                }
            }
        }

        return java.util.Arrays.copyOf(indices, k);
    }
}