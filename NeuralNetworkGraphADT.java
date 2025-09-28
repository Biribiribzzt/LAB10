import java.util.List;
import java.util.ArrayList;
import java.util.Collections;
import java.io.BufferedReader;
import java.io.FileWriter;
import java.io.FileReader;
import java.io.IOException;
import java.io.PrintWriter;
import java.util.Arrays; // Added for Arrays.toString in main for debugging if needed
public class NeuralNetworkGraphADT {
    //adam optimizer
    public static void main(String[] args) {
        // --- Network Configuration ---
        // Use the generator to easily create a multi-layer network
        int inputSize = 16;
        int outputSize = 17; // FIX: Match the output size of the multiplication task (17 bits)
        int numHiddenLayers = 3; // Try changing this to 1, 2, 3, etc.
        int hiddenLayerSize = 128; // A slightly larger hidden layer can help with complex tasks
        int[] layerSizes = generateLayerSizes(inputSize, outputSize, numHiddenLayers, hiddenLayerSize);
        
        double learningRate = 0.0001; // A smaller learning rate is often better for deeper/wider networks
        NeuralNetwork nn = new NeuralNetwork(layerSizes, learningRate);

        System.out.println("Initial Neural Network Structure:");
        nn.printNetwork();

        int epochs = 1000; // We can use fewer epochs now as each epoch does more work
        int batchSize = 100; // Number of examples to process per epoch
        List<Double> epochData = new ArrayList<>();
        List<Double> accuracyData = new ArrayList<>();

        // --- Training Loop with Batching ---
        for (int epoch = 0; epoch < epochs; epoch++) {
            double epochError = 0.0;

            // Process a "batch" of examples in each epoch
            for (int i = 0; i < batchSize; i++) {
                int rand1 = (int)(Math.random() * 10);
                int rand2 = (int)(Math.random() * 10);
                double[] inputsarray1 = intergertobinary(rand1);
                double[] inputsarray2 = intergertobinary(rand2);
                double[] inputs = new double[16];
                System.arraycopy(inputsarray1, 0, inputs, 0, 8);
                System.arraycopy(inputsarray2, 0, inputs, 8, 8);

                double[] target = intergertobinMUL(rand1, rand2);

                // Forward pass
                double[] output = nn.feedForward(inputs);

                // Backward pass
                nn.backpropagate(target);

                // Update the weights (this happens after each example in SGD)
                nn.updateWeights();

                // Accumulate the error for this example
                for (int j = 0; j < target.length; j++) {
                    epochError += Math.pow(output[j] - target[j], 2);
                }
            }

            // Log data at the end of each epoch
            double averageError = epochError / batchSize; // Average error over the entire batch
            System.out.printf("Epoch: %d, Average Error: %.6f%n", (epoch + 1), averageError);
            epochData.add((double)epoch + 1);
            accuracyData.add(averageError);
        }
        System.out.println("Training complete.");



        System.out.println("\nTrained Neural Network Structure:");
        nn.printNetwork();

        // Test 
        System.out.println("\nTesting the trained network:");
        for (int i = 0; i < 20; i++) {
    int rand1 = (int)(Math.random() * 10);
    int rand2 = (int)(Math.random() * 10);
    double[] inputsarray1 = intergertobinary(rand1);
    double[] inputsarray2 = intergertobinary(rand2);
    double[] inputs = new double[16];

    for (int j = 0; j < 8; j++) {
        inputs[j] = inputsarray1[j];
    }
    for (int j = 0; j < 8; j++) {
        inputs[j + 8] = inputsarray2[j];
    }

    // FIX: Test with the same task the network was trained on (multiplication)
    double[] result = intergertobinMUL(rand1, rand2);
    double[] predicted = nn.predict(inputs);
    double predictint = binarytointeger(predicted);
    double resultint = binarytointeger(result);
    double accuracy = resultint == 0 ? (predictint == 0 ? 100.0 : 0.0) : (1 - Math.abs((predictint - resultint) / resultint)) * 100;
    System.out.printf("Input: [%d * %d], Predicted: %.0f, Actual: %.0f, Accuracy: %.2f%%\n", (int)binarytointeger(inputsarray1), (int)binarytointeger(inputsarray2), predictint, resultint, accuracy);
}
    // Plot graph
    GraphPlotter.createAndShowGui(epochData, accuracyData, "Training Progress", "Epoch", "Error (%)");


        // Export model data to CSV files
        nn.exportModelDataToCsv("trained_model_data");
        System.out.println("\nModel data exported to trained_model_data_neurons.csv and trained_model_data_weights.csv");
    }

    /**
     * Generates the layer sizes array for a neural network with multiple hidden layers.
     * @param inputSize The number of neurons in the input layer.
     * @param outputSize The number of neurons in the output layer.
     * @param numHiddenLayers The number of hidden layers.
     * @param hiddenLayerSize The number of neurons in each hidden layer.
     * @return An array representing the network architecture.
     */
    public static int[] generateLayerSizes(int inputSize, int outputSize, int numHiddenLayers, int hiddenLayerSize) {
        if (numHiddenLayers < 0 || inputSize <= 0 || outputSize <= 0 || (numHiddenLayers > 0 && hiddenLayerSize <= 0)) {
            throw new IllegalArgumentException("Invalid layer configuration parameters.");
        }
        int[] layerSizes = new int[numHiddenLayers + 2];
        layerSizes[0] = inputSize;
        for (int i = 1; i <= numHiddenLayers; i++) {
            layerSizes[i] = hiddenLayerSize;
        }
        layerSizes[numHiddenLayers + 1] = outputSize;
        return layerSizes;
    }
    /*
     * Interger to binary array conversion
     */
    public static double[] intergertobinary(int n) {
            String binaryString = Integer.toBinaryString(n);
            while (binaryString.length() < 8) {
                binaryString = "0" + binaryString;
            }
            double[] binaryArray = new double[8];
            for (int i = 0; i < 8; i++) {
                binaryArray[i] = binaryString.charAt(i) - '0'; 
            }
            return binaryArray;
        }
        /*
         * Interger to binary array conversion for sum with carry
         */
    public static double[] intergertobinPLUS (int a,int b) {
        int result = a + b;
        double[] binaryArray = new double[9];
        for (int i = 0; i < 9; i++) {
            binaryArray[8 - i] = result % 2;
            result = result / 2;
        }
        return binaryArray;
    }
    public static double[] intergertobinMINUS (int a,int b) {
        int result = a - b;
        double[] binaryArray = new double[9];
         if (result < 0){
            binaryArray[8] = 0;
            result = -result;
        } 
        else {
            binaryArray[8] = 1;
        }
        for (int i = 0; i < 9; i++) {
            binaryArray[8 - i] = result % 2;
            result = result / 2;
        }
        return binaryArray;
    }
    public static double[] intergertobinMUL (int a,int b) {
        int result = a * b;
        double[] binaryArray = new double[17];
        for (int i = 0; i < 17; i++) {
            binaryArray[16 - i] = result % 2;
            result = result / 2;
        }
        return binaryArray;
    }
    /*
     * binary array to interger conversion
     */
    public static int binarytointeger(double[] binaryArray) {
        int result = 0;
        for (int i = 0; i < binaryArray.length; i++) {
            int element = (double)binaryArray[i] > 0.5 ? 1 : 0; // Thresholding
            result = result * 2 + element;
        }
        return result;
    }

    public static class NeuralNetwork {

      
        private static class Neuron {
            final String id;        // name of the NN
            double activation = 0;  // Sigmoid output
            double delta = 0;       // delta value for backpropagation

            Neuron(String id) {
                this.id = id;
            }
        }

        private final List<List<Neuron>> layers;
        private final double learningRate;

        // --- Performance Optimization: Replace Graph with direct data structures ---
        private double[][][] weights; // [layer][fromNeuron][toNeuron]
        private double[][][] m;       // Adam's 1st moment
        private double[][][] v;       // Adam's 2nd moment
        // --------------------------------------------------------------------

        private final double beta1 = 0.9;
        private final double beta2 = 0.999;
        private final double epsilon = 1e-8;
        private long t = 0; // Time step for Adam

        /**
         * Constructor to build the network from a given architecture.
         */
        public NeuralNetwork(int[] layerSizes, double learningRate) {
            this.layers = new ArrayList<>();
            this.learningRate = learningRate;

            // 1. Create neurons and layers
            for (int i = 0; i < layerSizes.length; i++) {
                List<Neuron> currentLayer = new ArrayList<>();
                for (int j = 0; j < layerSizes[i]; j++) {
                    String id = "L" + i + "N" + j;
                    Neuron neuron = new Neuron(id);
                    currentLayer.add(neuron);
                }
                layers.add(currentLayer);
                
                // Add a bias neuron to every layer except the output layer
                if (i < layerSizes.length - 1) {
                    String id = "L" + i + "B";
                    Neuron biasNeuron = new Neuron(id);
                    biasNeuron.activation = 1.0; // Bias activation is always 1
                    currentLayer.add(biasNeuron);
                }
            }

            // 2. Initialize weight and Adam optimizer arrays
            weights = new double[layers.size() - 1][][];
            m = new double[layers.size() - 1][][];
            v = new double[layers.size() - 1][][];

            for (int i = 0; i < layers.size() - 1; i++) {
                int fromLayerSize = layers.get(i).size(); // Includes bias
                int toLayerSize = layers.get(i + 1).size();
                if (i + 1 == layers.size() - 1) { // If next layer is output layer
                    toLayerSize = layers.get(i + 1).size(); // No bias in output layer
                }

                weights[i] = new double[fromLayerSize][toLayerSize];
                m[i] = new double[fromLayerSize][toLayerSize];
                v[i] = new double[fromLayerSize][toLayerSize];

                for (int j = 0; j < fromLayerSize; j++) {
                    for (int k = 0; k < toLayerSize; k++) {
                        weights[i][j][k] = Math.random() * 2 - 1; // Initialize with random weights
                    }
                }
            }
        }
        /**
         * Constructor to load a pre-trained network from files.
         * @param layerSizes The architecture of the network.
         * @param modelPrefix The prefix of the saved model files.
         */
        public NeuralNetwork(int[] layerSizes, String modelPrefix) {
            // 1. Build the network structure just like the training constructor
            this(layerSizes, 0.0); // Learning rate is not needed for prediction

            // 2. Load the weights from the specified CSV file
            try {
                loadWeightsFromCsv(modelPrefix + "_weights.csv");
                System.out.println("Successfully loaded weights from " + modelPrefix + "_weights.csv");
            } catch (IOException e) {
                System.err.println("Error loading weights from CSV: " + e.getMessage());
                throw new RuntimeException("Could not load model weights.", e);
            }
        }

        /**
         * Helper method to load weights from a CSV file into the existing graph structure.
         * @param weightsFilePath The path to the weights CSV file.
         * @throws IOException If there is an error reading the file.
         */
        private void loadWeightsFromCsv(String weightsFilePath) throws IOException {
            try (BufferedReader br = new BufferedReader(new FileReader(weightsFilePath))) {
                String line;
                br.readLine(); // Skip header line

                while ((line = br.readLine()) != null) {
                    String[] values = line.split(",");
                    String fromId = values[0];
                    String toId = values[1];
                    double weight = Double.parseDouble(values[2]);

                    // Find the indices from the neuron IDs
                    int fromLayer = -1, fromNeuronIdx = -1, toLayer = -1, toNeuronIdx = -1;

                    for (int i = 0; i < layers.size(); i++) {
                        for (int j = 0; j < layers.get(i).size(); j++) {
                            if (layers.get(i).get(j).id.equals(fromId)) {
                                fromLayer = i;
                                fromNeuronIdx = j;
                            }
                            if (layers.get(i).get(j).id.equals(toId)) {
                                toLayer = i;
                                toNeuronIdx = j;
                            }
                        }
                    }
                    if (fromLayer != -1 && toLayer != -1) {
                        weights[fromLayer][fromNeuronIdx][toNeuronIdx] = weight;
                    }
                }
            }
        }

        /**
         * Performs a forward pass through the network.
         */
        public double[] feedForward(double[] inputValues) {
            if (inputValues.length != layers.get(0).size() - 1) { // -1 for bias
                throw new IllegalArgumentException("Input size does not match number of input neurons");
            }
            List<Neuron> inputLayer = layers.get(0);
            for (int i = 0; i < inputValues.length; i++) {
                inputLayer.get(i).activation = inputValues[i];
            }

            // Propagate forward from the first hidden layer
            for (int i = 1; i < layers.size(); i++) {
                List<Neuron> prevLayer = layers.get(i - 1);
                List<Neuron> currentLayer = layers.get(i);

                for (int j = 0; j < currentLayer.size(); j++) {
                    if (currentLayer.get(j).id.endsWith("B")) continue;
                    double sum = 0.0;
                    for (int k = 0; k < prevLayer.size(); k++) {
                        sum += prevLayer.get(k).activation * weights[i - 1][k][j];
                    }
                    currentLayer.get(j).activation = sigmoid(sum);
                }
            }
            
            // Return the activations of the output layer's neurons
            List<Neuron> outputLayer = layers.get(layers.size() - 1);
            double[] outputs = new double[outputLayer.size()];
            for (int i = 0; i < outputLayer.size(); i++) {
                outputs[i] = outputLayer.get(i).activation;
            }
            return outputs;
        }

        /**
         * backpropagation algorithm to adjust weights based on error
         */
        private void backpropagate(double[] targetValues) {
            //  Calculate delta for the output layer
            List<Neuron> outputLayer = layers.get(layers.size() - 1);
            for (int i = 0; i < outputLayer.size(); i++) {
                Neuron neuron = outputLayer.get(i);
                double error = neuron.activation - targetValues[i];
                // The delta rule for the output layer
                neuron.delta = error * sigmoidDerivative(neuron.activation);
            }

            // Propagate deltas to hidden layers (in reverse order)
            for (int i = layers.size() - 2; i >= 1; i--) {
                List<Neuron> currentLayer = layers.get(i);
                List<Neuron> nextLayer = layers.get(i + 1);
                for (int j = 0; j < currentLayer.size(); j++) {
                    double sumOfWeightedDeltas = 0.0;
                    for (int k = 0; k < nextLayer.size(); k++) {
                        if (nextLayer.get(k).id.endsWith("B")) continue;
                        sumOfWeightedDeltas += weights[i][j][k] * nextLayer.get(k).delta;
                    }
                    Neuron neuron = currentLayer.get(j);
                    neuron.delta = sumOfWeightedDeltas * sigmoidDerivative(neuron.activation);
                }
            }
        }

        /**
         * Updates all the network weights based on the calculated deltas using Adam optimizer.
         */
        private void updateWeights() {
            t++; // Increment timestep

            for (int i = 0; i < weights.length; i++) { // For each layer of weights
                List<Neuron> fromLayer = layers.get(i);
                List<Neuron> toLayer = layers.get(i + 1);
                for (int j = 0; j < weights[i].length; j++) { // From neuron
                    for (int k = 0; k < weights[i][j].length; k++) { // To neuron
                        double gradient = fromLayer.get(j).activation * toLayer.get(k).delta;

                        // Adam update
                        m[i][j][k] = beta1 * m[i][j][k] + (1 - beta1) * gradient;
                        v[i][j][k] = beta2 * v[i][j][k] + (1 - beta2) * Math.pow(gradient, 2);

                        double m_hat = m[i][j][k] / (1 - Math.pow(beta1, t));
                        double v_hat = v[i][j][k] / (1 - Math.pow(beta2, t));

                        weights[i][j][k] -= learningRate * m_hat / (Math.sqrt(v_hat) + epsilon);
                    }
                }
            }
        }
        
        public double[] predict(double[] input) {
            return feedForward(input);
        }

        private double sigmoid(double x) {
            return 1.0 / (1.0 + Math.exp(-x));
        }

        private double sigmoidDerivative(double sigmoidActivation) {
            return sigmoidActivation * (1 - sigmoidActivation);
        }
        
        public void printNetwork() {
            for (List<Neuron> layer : layers) {
                for (Neuron n : layer) {
                    System.out.print(n.id + " ");
                }
                System.out.println();
            }
            System.out.println("Note: Weights are now stored in an optimized array structure and not printed here.");
        }

        /**
         * Exports the current state of the neural network (neuron activations, deltas, and edge weights)
         * to CSV files.
         * @param filenamePrefix The prefix for the output CSV files (e.g., "trained_model_data").
         */
        public void exportModelDataToCsv(String filenamePrefix) {
            // Export Neuron data
            try (PrintWriter neuronWriter = new PrintWriter(new FileWriter(filenamePrefix + "_neurons.csv"))) {
                neuronWriter.println("LayerIndex,NeuronID,Activation,Delta");
                for (int i = 0; i < layers.size(); i++) {
                    List<Neuron> layer = layers.get(i);
                    for (Neuron neuron : layer) {
                        neuronWriter.printf("%d,%s,%.6f,%.6f%n", i, neuron.id, neuron.activation, neuron.delta);
                    }
                }
            } catch (IOException e) {
                System.err.println("Error writing neuron data to CSV: " + e.getMessage());
            }

            // Export Weight data
            try (PrintWriter weightWriter = new PrintWriter(new FileWriter(filenamePrefix + "_weights.csv"))) {
                weightWriter.println("FromNeuronID,ToNeuronID,Weight");
                for (int i = 0; i < weights.length; i++) {
                    List<Neuron> fromLayer = layers.get(i);
                    List<Neuron> toLayer = layers.get(i + 1);
                    for (int j = 0; j < weights[i].length; j++) {
                        for (int k = 0; k < weights[i][j].length; k++) {
                            String fromId = fromLayer.get(j).id;
                            String toId = toLayer.get(k).id;
                            weightWriter.printf("%s,%s,%.6f%n", fromId, toId, weights[i][j][k]);
                        }
                    }
                }
            } catch (IOException e) {
                System.err.println("Error writing weight data to CSV: " + e.getMessage());
            }
        }
    }
}