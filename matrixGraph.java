import java.util.ArrayList;
import java.util.List;

public class matrixGraph<V, E> implements GraphADT<V, E> {

    private boolean isDirected;
    private List<Vertex<V>> vertices;
    private Edge<E>[][] adjMatrix;
    private int numEdges;

    private static class InnerVertex<V> implements Vertex<V> {
        private V element;
        private int index;

        public InnerVertex(V element, int index) {
            this.element = element;
            this.index = index;
        }

        @Override
        public V getElement() {
            return element;
        }

        public int getIndex() {
            return index;
        }

        public void setIndex(int index) {
            this.index = index;
        }
    }

    private static class InnerEdge<E> implements Edge<E> {
        private E element;

        public InnerEdge(E element) {
            this.element = element;
        }

        @Override
        public E getElement() {
            return element;
        }
    }

    @SuppressWarnings("unchecked")
    public matrixGraph(boolean isDirected) {
        this.isDirected = isDirected;
        this.vertices = new ArrayList<>();
        this.adjMatrix = (Edge<E>[][]) new Edge[0][0];
        this.numEdges = 0;
    }

    @Override
    public int numVertices() {
        return vertices.size();
    }

    @Override
    public int numEdges() {
        return numEdges;
    }

    @Override
    public Iterable<Vertex<V>> vertices() {
        return new ArrayList<>(vertices);
    }

    @Override
    public Iterable<Edge<E>> edges() {
        List<Edge<E>> edgeList = new ArrayList<>();
        for (int i = 0; i < numVertices(); i++) {
            for (int j = 0; j < numVertices(); j++) {
                if (adjMatrix[i][j] != null) {
                    if (isDirected || i <= j) { // Avoid duplicates in undirected graphs
                        edgeList.add(adjMatrix[i][j]);
                    }
                }
            }
        }
        return edgeList;
    }

    @Override
    public Edge<E> getEdge(Vertex<V> u, Vertex<V> v) {
        InnerVertex<V> from = validate(u);
        InnerVertex<V> to = validate(v);
        return adjMatrix[from.getIndex()][to.getIndex()];
    }

    @Override
    @SuppressWarnings("unchecked")
    public Vertex<V>[] endVertices(Edge<E> e) {
        for (int i = 0; i < numVertices(); i++) {
            for (int j = 0; j < numVertices(); j++) {
                if (adjMatrix[i][j] == e) {
                    Vertex<V>[] endpoints = (Vertex<V>[]) new Vertex[2];
                    endpoints[0] = vertices.get(i);
                    endpoints[1] = vertices.get(j);
                    return endpoints;
                }
            }
        }
        throw new IllegalArgumentException("Edge not found in the graph");
    }

    @Override
    public Vertex<V> opposite(Vertex<V> v, Edge<E> e) {
        Vertex<V>[] ends = endVertices(e);
        if (ends[0].equals(v)) {
            return ends[1];
        } else if (ends[1].equals(v)) {
            return ends[0];
        } else {
            throw new IllegalArgumentException("Vertex is not incident to this edge");
        }
    }

    @Override
    public int outDegree(Vertex<V> v) {
        InnerVertex<V> vert = validate(v);
        int count = 0;
        for (int j = 0; j < numVertices(); j++) {
            if (adjMatrix[vert.getIndex()][j] != null) {
                count++;
            }
        }
        return count;
    }

    @Override
    public int inDegree(Vertex<V> v) {
        InnerVertex<V> vert = validate(v);
        int count = 0;
        for (int i = 0; i < numVertices(); i++) {
            if (adjMatrix[i][vert.getIndex()] != null) {
                count++;
            }
        }
        return count;
    }

    @Override
    public Iterable<Edge<E>> outgoingEdges(Vertex<V> v) {
        InnerVertex<V> vert = validate(v);
        List<Edge<E>> edges = new ArrayList<>();
        for (int j = 0; j < numVertices(); j++) {
            if (adjMatrix[vert.getIndex()][j] != null) {
                edges.add(adjMatrix[vert.getIndex()][j]);
            }
        }
        return edges;
    }

    @Override
    public Iterable<Edge<E>> incomingEdges(Vertex<V> v) {
        InnerVertex<V> vert = validate(v);
        List<Edge<E>> edges = new ArrayList<>();
        for (int i = 0; i < numVertices(); i++) {
            if (adjMatrix[i][vert.getIndex()] != null) {
                edges.add(adjMatrix[i][vert.getIndex()]);
            }
        }
        return edges;
    }

    @Override
    public Vertex<V> insertVertex(V element) {
        if (element == null) throw new IllegalArgumentException("Vertex element cannot be null");
        int newIndex = vertices.size();
        InnerVertex<V> newVertex = new InnerVertex<>(element, newIndex);
        vertices.add(newVertex);
        resizeMatrix(numVertices());
        return newVertex;
    }

    @Override
    public Edge<E> insertEdge(Vertex<V> u, Vertex<V> v, E element) {
        if (getEdge(u, v) != null) throw new IllegalArgumentException("Edge already exists");
        InnerVertex<V> from = validate(u);
        InnerVertex<V> to = validate(v);
        Edge<E> newEdge = new InnerEdge<>(element);
        adjMatrix[from.getIndex()][to.getIndex()] = newEdge;
        if (!isDirected) {
            adjMatrix[to.getIndex()][from.getIndex()] = newEdge;
        }
        numEdges++;
        return newEdge;
    }

    @Override
    public void removeVertex(Vertex<V> v) {
        throw new UnsupportedOperationException("Removing a vertex is not supported in this matrix implementation due to complexity of re-indexing.");
    }

    @Override
    public void removeEdge(Edge<E> e) {
        Vertex<V>[] ends = endVertices(e); // This will throw if edge not found
        InnerVertex<V> u = validate(ends[0]);
        InnerVertex<V> v = validate(ends[1]);
        adjMatrix[u.getIndex()][v.getIndex()] = null;
        if (!isDirected) {
            adjMatrix[v.getIndex()][u.getIndex()] = null;
        }
        numEdges--;
    }

    private InnerVertex<V> validate(Vertex<V> v) {
        if (!(v instanceof InnerVertex)) throw new IllegalArgumentException("Invalid vertex");
        InnerVertex<V> vert = (InnerVertex<V>) v;
        if (vert.getIndex() >= vertices.size() || !vertices.get(vert.getIndex()).equals(vert)) {
            throw new IllegalArgumentException("Vertex does not exist in this graph");
        }
        return vert;
    }

    @SuppressWarnings("unchecked")
    private void resizeMatrix(int newSize) {
        if (newSize <= adjMatrix.length) return;
        Edge<E>[][] newMatrix = (Edge<E>[][]) new Edge[newSize][newSize];
        for (int i = 0; i < adjMatrix.length; i++) {
            System.arraycopy(adjMatrix[i], 0, newMatrix[i], 0, adjMatrix.length);
        }
        adjMatrix = newMatrix;
    }
}
