import java.util.List;
import java.util.Random;
import java.util.ArrayList;
import javax.swing.SwingUtilities;
import java.util.Arrays;

public class SimpleNN {
    //adam optimizer
    public static void main(String[] args) {
        // Define the network architecture: {input nodes, hidden nodes, ..., output nodes}
        int[] layerSizes = {16, 16, 9}; // 2 inputs, 3 hidden neurons, 1 output
        NeuralNetwork nn = new NeuralNetwork(layerSizes);

        System.out.println("Initial Neural Network Structure:");
        nn.printNetwork();

        // Train the network
        long epochs = 10000;
        double learningRate = 0.1;
        List<Double> epochData = new ArrayList<>();
        List<Double> accuracyData = new ArrayList<>();
        System.out.println("\nStarting training for " + epochs + " epochs with learning rate " + learningRate + "...");
        for(long epoch = 0; epoch < epochs; epoch++) {
            double epochError = 0.0;
                // Randomly select a training example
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
                // 1. Forward pass to get the output
                double[]output = nn.feedForward(inputs);

                // 2. Calculate error and propagate it backward
                nn.backpropagate(target);

                // 3. Update the weights
                nn.updateWeights(learningRate);

                // Calculate total error for this epoch (Mean Squared Error)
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

        // Test the trained network
        System.out.println("\nTesting the trained network:");
        for (int i = 0; i < 20; i++) {
    int rand1 = (int)(Math.random() * 255);
    int rand2 = (int)(Math.random() * 255);
    double[] inputsarray1 = intergertobinary(rand1);
    double[] inputsarray2 = intergertobinary(rand2);
    double[] inputs = new double[16];

    // Corrected loop to combine inputsarray1
    for (int j = 0; j < 8; j++) {
        inputs[j] = inputsarray1[j];
    }
    // Corrected loop to combine inputsarray2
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
    // Plot the training graph
    GraphPlotter.createAndShowGui(epochData, accuracyData, "Training Progress", "Epoch", "Error (%)");


    }
    public static double[] intergertobinary(int n) {
            String binaryString = Integer.toBinaryString(n);
            // Pad with leading zeros to ensure 8 bits
            while (binaryString.length() < 8) {
                binaryString = "0" + binaryString;
            }
            double[] binaryArray = new double[8];
            for (int i = 0; i < 8; i++) {
                binaryArray[i] = binaryString.charAt(i) - '0'; // Convert char '0'/'1' to double 0.0/1.0
            }
            return binaryArray;
    }
    //addition of two interger to binary with carry over
    public static double[] intergertobin (int a,int b) {
        int result = a + b;
        double[] binaryArray = new double[9];
        for (int i = 0; i < 9; i++) {
            binaryArray[8 - i] = result % 2;
            result = result / 2;
        }
        return binaryArray;
    } 
    public static int binarytointeger(double[] binaryArray) {
        int result = 0;
        for (int i = 0; i < binaryArray.length; i++) {
            int element = (double)binaryArray[i] > 0.5 ? 1 : 0; // Thresholding
            result = result * 2 + element;
        }
        return result;
    }

    /**
     * A private nested class to encapsulate all Neural Network logic.
     * It uses a generic Graph ADT to represent the underlying structure.
     */
    private static class NeuralNetwork {

        // A Neuron holds its own state, making the network easier to manage.
        private static class Neuron {
            final String id;
            Vertex<Neuron> vertex; // Made non-final to allow setting it after creation
            double activation = 0;
            double weightedSum = 0; // The sum 'z' before activation, needed for backprop
            double delta = 0;       // The error term 'δ' for backpropagation

            Neuron(String id) {
                this.id = id;
            }
            Vertex<Neuron> getVertex() {
                return vertex;
            }
        }

        private final GraphADT<Neuron, Double> graph;
        private final List<List<Neuron>> layers;

        /**
         * Constructor to build the network from a given architecture.
         */
        public NeuralNetwork(int[] layerSizes) {
            this.graph = new AdjacencyMapGraph<>(true);
            this.layers = new ArrayList<>();

            // 1. Create all neurons and add them to layers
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

            // 2. Connect layers with random weights
            for (int i = 0; i < layers.size() - 1; i++) {
                for (Neuron fromNeuron : layers.get(i)) {
                    for (Neuron toNeuron : layers.get(i + 1)) {
                        // Don't connect bias nodes of the next layer
                        if (!toNeuron.id.endsWith("B")) {
                            double initialWeight = Math.random() * 2 - 1;
                            graph.insertEdge(fromNeuron.vertex, toNeuron.vertex, initialWeight);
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
                    for (Edge<Double> edge : graph.incomingEdges(neuron.vertex)) {
                        Vertex<Neuron> sourceVertex = graph.endVertices(edge)[0];
                        sum += sourceVertex.getElement().activation * edge.getElement();
                    }
                    neuron.weightedSum = sum; // Store sum 'z'
                    neuron.activation = sigmoid(sum);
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
         * The core of learning: calculates error and propagates it backward.
         * This is the improved, complete version.
         */
        private void backpropagate(double[] targetValues) {
            // Step 1: Calculate delta for the output layer
            List<Neuron> outputLayer = layers.get(layers.size() - 1);
            for (int i = 0; i < outputLayer.size(); i++) {
                Neuron neuron = outputLayer.get(i);
                double error = neuron.activation - targetValues[i];
                // The delta rule for the output layer
                neuron.delta = error * sigmoidDerivative(neuron.activation);
            }

            // Step 2: Propagate deltas to hidden layers (in reverse order)
            for (int i = layers.size() - 2; i >= 1; i--) {
                for (Neuron neuron : layers.get(i)) {
                    double sumOfWeightedDeltas = 0.0;
                    // Sum the "error contribution" of this neuron to the next layer
                    for (Edge<Double> edge : graph.outgoingEdges(neuron.vertex)) {
                        Vertex<Neuron> targetVertex = graph.endVertices(edge)[1];
                        sumOfWeightedDeltas += edge.getElement() * targetVertex.getElement().delta;
                    }
                    // The delta rule for hidden layers
                    neuron.delta = sumOfWeightedDeltas * sigmoidDerivative(neuron.activation);
                }
            }
        }

        /**
         * Updates all the network weights based on the calculated deltas.
         */
        private void updateWeights(double learningRate) {
            // A class to hold the information needed to update an edge.
            class EdgeUpdate {
                final Edge<Double> edgeToRemove;
                final Vertex<Neuron> from;
                final Vertex<Neuron> to;
                final double newWeight;

                EdgeUpdate(Edge<Double> edge, Vertex<Neuron> from, Vertex<Neuron> to, double newWeight) {
                    this.edgeToRemove = edge;
                    this.from = from;
                    this.to = to;
                    this.newWeight = newWeight;
                }
            }

            List<EdgeUpdate> updates = new ArrayList<>();

            for (int i = 0; i < layers.size() - 1; i++) {
                for (Neuron fromNeuron : layers.get(i)) {
                    for (Edge<Double> edge : graph.outgoingEdges(fromNeuron.vertex)) {
                        Vertex<Neuron>[] endpoints = graph.endVertices(edge);
                        Neuron toNeuron = endpoints[1].getElement();
                        double gradient = fromNeuron.activation * toNeuron.delta;
                        double currentWeight = edge.getElement();
                        double newWeight = currentWeight - learningRate * gradient;
                        updates.add(new EdgeUpdate(edge, endpoints[0], endpoints[1], newWeight));
                    }
                }
            }

            // Now, apply all the updates safely.
            for (EdgeUpdate update : updates) {
                graph.removeEdge(update.edgeToRemove);
                graph.insertEdge(update.from, update.to, update.newWeight);
            }
        }
        
        /**
         * A complete training cycle for a given number of epochs.
         */
        public void train(double[][] inputs, double[][] targets, long epochs, double learningRate) {
            for (long epoch = 0; epoch < epochs; epoch++) {
                double epochError = 0.0;
                for (int i = 0; i < inputs.length; i++) {
                    // 1. Forward pass to get the output
                    double[] output = feedForward(inputs[i]);

                    // 2. Calculate error and propagate it backward
                    backpropagate(targets[i]);

                    // 3. Update the weights
                    updateWeights(learningRate);
                    
                    // Calculate total error for this epoch (Mean Squared Error)
                    for (int j = 0; j < targets[i].length; j++) {
                        epochError += Math.pow(output[j] - targets[i][j], 2);
                    }
                }
                if ((epoch + 1) % 1000 == 0) {
                    System.out.println("Epoch: " + (epoch + 1) + ", Error: " + (epochError / inputs.length) + ", accuracy: " + (1 - epochError / inputs.length) * 100 + "%");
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
            // Derivative of sigmoid(x) is sigmoid(x) * (1 - sigmoid(x))
            return sigmoidActivation * (1 - sigmoidActivation);
        }
        
        public void printNetwork() {
            for (List<Neuron> layer : layers) {
                for (Neuron n : layer) {
                    System.out.print(n.id + " -> ");
                    if (graph.outgoingEdges(n.vertex).iterator().hasNext()) {
                        for (Edge<Double> e : graph.outgoingEdges(n.vertex)) {
                            Vertex<Neuron>[] ends = graph.endVertices(e);
                            System.out.printf("%s(%.2f) ", ends[1].getElement().id, e.getElement());
                        }
                    }
                    System.out.println();
                }
            }
        }
    }
}