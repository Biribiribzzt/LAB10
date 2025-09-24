import java.util.List;
import java.util.ArrayList;
import java.io.BufferedReader;
import java.io.FileWriter;
import java.io.FileReader;
import java.io.IOException;
import java.io.PrintWriter;
import java.util.Arrays; // Added for Arrays.toString in main for debugging if needed
public class NeuralNetworkGraphADT {
    //adam optimizer
    public static void main(String[] args) {
        int[] layerSizes = {16, 64, 9}; // 2 inputs, 3 hidden neurons, 1 output
        double learningRate = 0.001;
        NeuralNetwork nn = new NeuralNetwork(layerSizes, learningRate);

        System.out.println("Initial Neural Network Structure:");
        nn.printNetwork();
        
        long epochs = 50000;
        List<Double> epochData = new ArrayList<>();
        List<Double> accuracyData = new ArrayList<>();
        System.out.println("\nStarting training for " + epochs + " epochs with learning rate " + learningRate + "...");
        for(long epoch = 0; epoch < epochs; epoch++) {
            double epochError = 0.0;
                int rand1 = (int)(Math.random() * 255);
                int rand2 = (int)(Math.random() * 255);
                double[]inputsarray1= intergertobinary(rand1);
                double[]inputsarray2 = intergertobinary(rand2);
                double[]inputs = new double[16];
                for (int i = 0; i < 8; i++) {
                    inputs[i] = inputsarray1[i];
                }
                for (int i = 0; i < 8; i++) {
                    inputs[i + 8] = inputsarray2[i];
                }
                double[]target = intergertobin(rand1, rand2);
                //  Forward pass 
                double[]output = nn.feedForward(inputs);

                // backward pass
                nn.backpropagate(target);

                // Update the weights
                nn.updateWeights();

                // MSE
                for (int j = 0; j < target.length; j++) {
                    epochError += Math.pow(output[j] - target[j], 2);
            }
           // Log data every 10 epochs for plotting
            if ((epoch + 1) % 10 == 0) {
                double accuracy = (1 - epochError / inputs.length) * 100;
                System.out.println("Epoch: " + (epoch + 1) + ", Error: " + (epochError / inputs.length) + ", Accuracy: " + accuracy + "%");
                epochData.add((double)epoch + 1);
                accuracyData.add(epochError);
            }
        }
        System.out.println("Training complete.");

        System.out.println("\nTrained Neural Network Structure:");
        nn.printNetwork();

        // Test 
        System.out.println("\nTesting the trained network:");
        for (int i = 0; i < 20; i++) {
    int rand1 = (int)(Math.random() * 255);
    int rand2 = (int)(Math.random() * 255);
    double[] inputsarray1 = intergertobinary(rand1);
    double[] inputsarray2 = intergertobinary(rand2);
    double[] inputs = new double[16];

    for (int j = 0; j < 8; j++) {
        inputs[j] = inputsarray1[j];
    }
    for (int j = 0; j < 8; j++) {
        inputs[j + 8] = inputsarray2[j];
    }

    double[] result = intergertobin(rand1, rand2);
    double[] predicted = nn.predict(inputs);
    double predictint = binarytointeger(predicted);
    double resultint = binarytointeger(result);
    double accuracy = (1 - Math.abs((predictint - resultint) / resultint)) * 100;
    System.out.printf("Input: [%d, %d], Predicted: %.2f, Actual: %.2f, Accuracy: %.2f%%\n",binarytointeger(inputsarray1), binarytointeger(inputsarray2),predictint, resultint, accuracy);
}
    // Plot graph
    GraphPlotter.createAndShowGui(epochData, accuracyData, "Training Progress", "Epoch", "Error (%)");


        // Export model data to CSV files
        nn.exportModelDataToCsv("trained_model_data");
        System.out.println("\nModel data exported to trained_model_data_neurons.csv and trained_model_data_weights.csv");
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
    public static double[] intergertobin (int a,int b) {
        int result = a + b;
        double[] binaryArray = new double[9];
        for (int i = 0; i < 9; i++) {
            binaryArray[8 - i] = result % 2;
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

    /**
     *
     * Graph ADT representation of a Neural Network
     */
    public static class NeuralNetwork {

      
        private static class Neuron {
            final String id;        // name of the NN
            Vertex<Neuron> vertex;  // Back-reference to its vertex in the graph
            double activation = 0;  // Sigmoid output
            double delta = 0;       // delta value for backpropagation

            Neuron(String id) {
                this.id = id;
            }
        }

        private final GraphADT<Neuron, EdgeProperties> graph;
        private final List<List<Neuron>> layers;
        private final double learningRate;
        private final double beta1 = 0.9;
        private final double beta2 = 0.999;
        private final double epsilon = 1e-8;
        private long t = 0; // Time step for Adam

        /**
         * Constructor to build the network from a given architecture.
         */
        public NeuralNetwork(int[] layerSizes, double learningRate) {
            this.graph = new AdjacencyMapGraph<>(true);
            this.layers = new ArrayList<>();
            this.learningRate = learningRate;

            /*
             * 1. Create neurons and layers
             */
            for (int i = 0; i < layerSizes.length; i++) {
                List<Neuron> currentLayer = new ArrayList<>();
                for (int j = 0; j < layerSizes[i]; j++) {
                    String id = "L" + i + "N" + j;
                    Neuron neuron = new Neuron(id);
                    Vertex<Neuron> vertex = graph.insertVertex(neuron);
                    neuron.vertex = vertex; // Set the vertex back on the neuron
                    currentLayer.add(neuron);
                }
                layers.add(currentLayer);
                
                // Add a bias neuron to every layer except the output layer
                if (i < layerSizes.length - 1) {
                    String id = "L" + i + "B";
                    Neuron biasNeuron = new Neuron(id);
                    Vertex<Neuron> vertex = graph.insertVertex(biasNeuron);
                    biasNeuron.vertex = vertex; // Set the vertex back on the neuron
                    biasNeuron.activation = 1.0; // Bias activation is always 1
                    currentLayer.add(biasNeuron);
                }
            }

            //  Connect layers with random weights
            for (int i = 0; i < layers.size() - 1; i++) {
                for (Neuron fromNeuron : layers.get(i)) {
                    for (Neuron toNeuron : layers.get(i + 1)) {
                        if (!toNeuron.id.endsWith("B")) {
                            double initialWeight = Math.random() * 2 - 1;
                            graph.insertEdge(fromNeuron.vertex, toNeuron.vertex, new EdgeProperties(initialWeight));
                        }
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

                    // Find the corresponding edge in the graph and update its weight
                    for (Edge<EdgeProperties> edge : graph.edges()) {
                        Vertex<Neuron>[] ends = graph.endVertices(edge);
                        if (ends[0].getElement().id.equals(fromId) && ends[1].getElement().id.equals(toId)) {
                            edge.getElement().weight = weight;
                            break; // Found and updated the edge
                        }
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
                for (Neuron neuron : layers.get(i)) {
                    if (neuron.id.endsWith("B")) continue; // Skip bias nodes

                    double sum = 0.0;
                    for (Edge<EdgeProperties> edge : graph.incomingEdges(neuron.vertex)) {
                        Vertex<Neuron> sourceVertex = graph.endVertices(edge)[0];
                        sum += sourceVertex.getElement().activation * edge.getElement().weight;
                    }
                    boolean isOutputLayer = (i == layers.size() - 1);
                    neuron.activation = isOutputLayer ? sigmoid(sum) : relu(sum); 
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
                for (Neuron neuron : layers.get(i)) {
                    double sumOfWeightedDeltas = 0.0;
                    // Sum the "error contribution" of this neuron to the next layer
                    for (Edge<EdgeProperties> edge : graph.outgoingEdges(neuron.vertex)) {
                        Vertex<Neuron> targetVertex = graph.endVertices(edge)[1];
                        sumOfWeightedDeltas += edge.getElement().weight * targetVertex.getElement().delta;
                    }
                    // The delta rule for hidden layers
                    neuron.delta = sumOfWeightedDeltas * reluDerivative(neuron.activation);
                }
            }
        }

        /**
         * Updates all the network weights based on the calculated deltas using Adam optimizer.
         */
        private void updateWeights() {
            t++; // Increment timestep

            for (int i = 0; i < layers.size() - 1; i++) {
                for (Neuron fromNeuron : layers.get(i)) {
                    for (Edge<EdgeProperties> edge : graph.outgoingEdges(fromNeuron.vertex)) {
                        Neuron toNeuron = graph.endVertices(edge)[1].getElement();
                        
                        EdgeProperties props = edge.getElement();
                        double gradient = fromNeuron.activation * toNeuron.delta;

                        // Adam update
                        props.m = beta1 * props.m + (1 - beta1) * gradient;
                        props.v = beta2 * props.v + (1 - beta2) * Math.pow(gradient, 2);

                        double m_hat = props.m / (1 - Math.pow(beta1, t));
                        double v_hat = props.v / (1 - Math.pow(beta2, t));

                        props.weight -= learningRate * m_hat / (Math.sqrt(v_hat) + epsilon);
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

        private double relu(double x) {
            return Math.max(0, x);
        }

        private double reluDerivative(double reluActivation) {
            // Derivative of ReLU is 1 if input was > 0, and 0 otherwise.
            // Since reluActivation is the output of relu(x), it's > 0 only if x was > 0.
            return reluActivation > 0 ? 1 : 0;
        }
        public void printNetwork() {
            for (List<Neuron> layer : layers) {
                for (Neuron n : layer) {
                    System.out.print(n.id + " -> ");
                    if (graph.outgoingEdges(n.vertex).iterator().hasNext()) {
                        for (Edge<EdgeProperties> e : graph.outgoingEdges(n.vertex)) {
                            Vertex<Neuron>[] ends = graph.endVertices(e);
                            System.out.printf("%s(%s) ", ends[1].getElement().id, e.getElement());
                        }
                    }
                    System.out.println();
                }
            }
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
                for (int i = 0; i < layers.size() - 1; i++) { // Iterate up to the second-to-last layer
                    for (Neuron fromNeuron : layers.get(i)) {
                        // Check if the neuron has outgoing edges (e.g., bias neurons in the last layer won't)
                        if (graph.outgoingEdges(fromNeuron.vertex) != null) {
                            for (Edge<EdgeProperties> edge : graph.outgoingEdges(fromNeuron.vertex)) {
                                Vertex<Neuron>[] ends = graph.endVertices(edge);
                                // ends[0] is fromNeuron, ends[1] is toNeuron
                                Neuron toNeuron = ends[1].getElement();
                                weightWriter.printf("%s,%s,%.6f%n", fromNeuron.id, toNeuron.id, edge.getElement().weight);
                            }
                        }
                    }
                }
            } catch (IOException e) {
                System.err.println("Error writing weight data to CSV: " + e.getMessage());
            }
        }
    }
}