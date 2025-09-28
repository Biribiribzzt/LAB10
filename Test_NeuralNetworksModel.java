import java.io.BufferedReader;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;

public class Test_NeuralNetworksModel {

    public static void main(String[] args) {
        // --- Step 1: Create a sample input file for prediction ---
        String inputFile = "prediction_input.csv";
        try (PrintWriter writer = new PrintWriter(new FileWriter(inputFile))) {
            writer.println("Number1,Number2");
            writer.println("98,18");
        } catch (IOException e) {
            System.err.println("Error creating sample input file: " + e.getMessage());
            return;
        }
        System.out.println("Created sample input file: " + inputFile);

        // --- Step 2: Load the trained Neural Network ---
        // Define the *exact same* network architecture used for training for correct weight loading.
        int inputSize = 16;
        int outputSize = 9;
        int numHiddenLayers = 2;
        int hiddenLayerSize = 32;
        int[] layerSizes = NeuralNetworkGraphADT.generateLayerSizes(inputSize, outputSize, numHiddenLayers, hiddenLayerSize);

        String modelPrefix = "trained_model_data";

        System.out.println("\nLoading trained model...");
        // Use the new constructor to load the model from files
        NeuralNetworkGraphADT.NeuralNetwork nn = new NeuralNetworkGraphADT.NeuralNetwork(layerSizes, modelPrefix);
        System.out.println("Model loaded successfully.");

        // --- Step 3: Read the input CSV and predict results ---
        System.out.println("\n--- Predictions ---");
        try (BufferedReader br = new BufferedReader(new FileReader(inputFile))) {
            String line;
            br.readLine(); // Skip header

            while ((line = br.readLine()) != null) {
                String[] values = line.split(",");
                if (values.length < 2) continue;

                int num1 = Integer.parseInt(values[0].trim());
                int num2 = Integer.parseInt(values[1].trim());

                // Prepare the input for the network (convert to binary)
                double[] inputs = prepareInput(num1, num2);

                // Get the prediction from the network
                double[] predictedBinary = nn.predict(inputs);

                // Convert the binary output back to an integer
                int predictedSum = NeuralNetworkGraphADT.binarytointeger(predictedBinary);
                int actualSum = num1 + num2;

                System.out.printf("Input: [%d, %d], Predicted Sum: %d, Actual Sum: %d\n",
                        num1, num2, predictedSum, actualSum);
            }
        } catch (IOException e) {
            System.err.println("Error reading prediction input file: " + e.getMessage());
        }
    }

    /**
     * Prepares the 16-element binary input array from two integers.
     * @param num1 The first integer.
     * @param num2 The second integer.
     * @return A 16-element double array representing the binary inputs.
     */
    private static double[] prepareInput(int num1, int num2) {
        double[] inputsArray1 = NeuralNetworkGraphADT.intergertobinary(num1);
        double[] inputsArray2 = NeuralNetworkGraphADT.intergertobinary(num2);
        double[] inputs = new double[16];

        System.arraycopy(inputsArray1, 0, inputs, 0, 8);
        System.arraycopy(inputsArray2, 0, inputs, 8, 8);

        return inputs;
    }
}