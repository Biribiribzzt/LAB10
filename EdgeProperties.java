/**
 * A container class to hold all properties of an edge (weight) in the neural network.
 * This is necessary for advanced optimizers like Adam that maintain state for each parameter.
 */
public class EdgeProperties {
    double weight;
    double m = 0.0; // Adam's first moment (momentum)
    double v = 0.0; // Adam's second moment (adaptive learning rate)

    public EdgeProperties(double initialWeight) {
        this.weight = initialWeight;
    }

    @Override
    public String toString() {
        return String.format("%.2f", weight);
    }
}