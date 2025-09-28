import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;

/**
 * A test class for the AdjacencyMapGraph's traversal methods.
 */
public class GraphTest {

    public static void main(String[] args) {
        // Create an undirected graph instance. V=String, E=Integer
        AdjacencyMapGraph<String, Integer> graph = new AdjacencyMapGraph<>(false);

        // --- Build the Graph Structure ---
        // The graph will have two components:
        // Component 1: A-B, A-C, B-D, C-D, C-E, D-F (forms a cycle)
        // Component 2: G-H

        // Add Vertices
        Vertex<String> vA = graph.insertVertex("A");
        Vertex<String> vB = graph.insertVertex("B");
        Vertex<String> vC = graph.insertVertex("C");
        Vertex<String> vD = graph.insertVertex("D");
        Vertex<String> vE = graph.insertVertex("E");
        Vertex<String> vF = graph.insertVertex("F");
        Vertex<String> vG = graph.insertVertex("G");
        Vertex<String> vH = graph.insertVertex("H");

        // Add Edges (edge values are arbitrary integers)
        graph.insertEdge(vA, vB, 1);
        graph.insertEdge(vA, vC, 2);
        graph.insertEdge(vB, vD, 3);
        graph.insertEdge(vC, vD, 4);
        graph.insertEdge(vC, vE, 5);
        graph.insertEdge(vD, vF, 6);
        graph.insertEdge(vG, vH, 7);

        System.out.println("Graph created with " + graph.numVertices() + " vertices and " + graph.numEdges() + " edges.");
        System.out.println("-----------------------------------------------\n");


        // --- Test Depth-First Search (DFS) ---
        System.out.println("--- Testing Depth-First Search (DFS) ---");
        Set<Vertex<String>> knownDFS = new HashSet<>();
        Map<Vertex<String>, Edge<Integer>> forestDFS = new HashMap<>();

        // We loop through all vertices to find all connected components
        for (Vertex<String> v : graph.vertices()) {
            if (!knownDFS.contains(v)) {
                System.out.println("Starting new DFS component from: " + v.getElement());
                AdjacencyMapGraph.dfs(graph, v, knownDFS, forestDFS);
            }
        }
        printForest("DFS Forest (Discovery Path)", forestDFS, graph);


        // --- Test Breadth-First Search (BFS) ---
        System.out.println("\n--- Testing Breadth-First Search (BFS) ---");
        Set<Vertex<String>> knownBFS = new HashSet<>();
        Map<Vertex<String>, Edge<Integer>> forestBFS = new HashMap<>();

        // We loop through all vertices to find all connected components
        for (Vertex<String> v : graph.vertices()) {
            if (!knownBFS.contains(v)) {
                System.out.println("Starting new BFS component from: " + v.getElement());
                AdjacencyMapGraph.bfs(graph, v, knownBFS, forestBFS);
            }
        }
        printForest("BFS Forest (Discovery Path)", forestBFS, graph);
    }

    /**
     * A helper method to print the contents of the traversal forest in a readable format.
     * @param title The title to print for this section.
     * @param forest The map representing the discovery edges.
     * @param graph The graph instance, used to find the 'opposite' vertex.
     */
    private static <V, E> void printForest(String title, Map<Vertex<V>, Edge<E>> forest, GraphADT<V, E> graph) {
        System.out.println(title + ":");
        if (forest.isEmpty()) {
            System.out.println("  (No discovery edges found for this component)");
            return;
        }
        // The forest map stores {destination -> edge}, so we iterate through it
        // to find the source of that edge and reconstruct the discovery path.
        for (Map.Entry<Vertex<V>, Edge<E>> entry : forest.entrySet()) {
            Vertex<V> destination = entry.getKey();
            Edge<E> edge = entry.getValue();
            // The 'opposite' of the destination on this edge is the source/parent.
            Vertex<V> source = graph.opposite(destination, edge);
            System.out.println(String.format("  - Vertex '%s' was discovered from '%s'",
                    destination.getElement(), source.getElement()));
        }
    }
}
