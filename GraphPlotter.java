import javax.swing.*;
import java.awt.*;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * A simple utility class to plot data on a 2D graph using Swing.
 */
public class GraphPlotter extends JPanel {

    private final List<Double> xData;
    private final List<Double> yData;
    private final String title;
    private final String xLabel;
    private final String yLabel;

    private final int padding = 30;
    private final int labelPadding = 25;
    private final Color gridColor = new Color(200, 200, 200, 200);

    public GraphPlotter(List<Double> xData, List<Double> yData, String title, String xLabel, String yLabel) {
        this.xData = xData;
        this.yData = yData;
        this.title = title;
        this.xLabel = xLabel;
        this.yLabel = yLabel;
    }

    @Override
    protected void paintComponent(Graphics g) {
        super.paintComponent(g);
        if (xData == null || yData == null || xData.isEmpty() || yData.isEmpty()) {
            return;
        }

        Graphics2D g2 = (Graphics2D) g;
        g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);

        double minX = Collections.min(xData);
        double maxX = Collections.max(xData);
        double minY = 0; // Start y-axis at 0 for accuracy
        double maxY = 10; // End y-axis at 100 for accuracy %

        double xScale = ((double) getWidth() - 2 * padding - labelPadding) / (maxX - minX);
        double yScale = ((double) getHeight() - 2 * padding - labelPadding) / (maxY - minY);

        // Create hatch marks and grid lines for y axis.
        for (int i = 0; i < 11; i++) {
            int x0 = padding + labelPadding;
            int x1 = getWidth() - padding;
            int y0 = getHeight() - ((i * (getHeight() - padding * 2 - labelPadding)) / 10 + padding + labelPadding);
            g2.setColor(gridColor);
            g2.drawLine(x0, y0, x1, y0); // horizontal grid line
            g2.setColor(Color.BLACK);
            String yLabelText = String.format("%.0f", minY + (maxY - minY) * i / 10.0);
            FontMetrics metrics = g2.getFontMetrics();
            int labelWidth = metrics.stringWidth(yLabelText);
            g2.drawString(yLabelText, x0 - labelWidth - 5, y0 + (metrics.getHeight() / 2) - 3);
        }

        // Create hatch marks and grid lines for x axis.
        int numXDivisions = Math.min(xData.size(), 10);
        for (int i = 0; i < numXDivisions + 1; i++) {
            if (xData.size() > 1) {
                int x0 = i * (getWidth() - padding * 2 - labelPadding) / numXDivisions + padding + labelPadding;
                int y0 = getHeight() - padding - labelPadding;
                @SuppressWarnings("unused")
                int y1 = y0 - 4;
                g2.setColor(gridColor);
                g2.drawLine(x0, y0, x0, padding); // vertical grid line
                g2.setColor(Color.BLACK);
                String xLabelText = String.format("%.0f", minX + (maxX - minX) * i / numXDivisions);
                FontMetrics metrics = g2.getFontMetrics();
                int labelWidth = metrics.stringWidth(xLabelText);
                g2.drawString(xLabelText, x0 - labelWidth / 2, y0 + metrics.getHeight() + 3);
            }
        }

        // Draw axes
        g2.drawLine(padding + labelPadding, getHeight() - padding - labelPadding, padding + labelPadding, padding); // y-axis
        g2.drawLine(padding + labelPadding, getHeight() - padding - labelPadding, getWidth() - padding, getHeight() - padding - labelPadding); // x-axis

        // Draw axis labels
        g2.drawString(title, getWidth() / 2 - g2.getFontMetrics().stringWidth(title) / 2, padding);
        g2.drawString(xLabel, getWidth() / 2 - g2.getFontMetrics().stringWidth(xLabel) / 2, getHeight() - 5);
        g2.drawString(yLabel, 10, getHeight() / 2);

        // Draw the actual data line
        List<Point> graphPoints = new ArrayList<>();
        for (int i = 0; i < xData.size(); i++) {
            int x1 = (int) ((xData.get(i) - minX) * xScale + padding + labelPadding);
            int y1 = (int) ((maxY - yData.get(i)) * yScale + padding);
            graphPoints.add(new Point(x1, y1));
        }

        g2.setColor(Color.BLUE);
        g2.setStroke(new BasicStroke(2f));
        for (int i = 0; i < graphPoints.size() - 1; i++) {
            int x1 = graphPoints.get(i).x;
            int y1 = graphPoints.get(i).y;
            int x2 = graphPoints.get(i + 1).x;
            int y2 = graphPoints.get(i + 1).y;
            g2.drawLine(x1, y1, x2, y2);
        }
    }

    /**
     * Creates a JFrame and displays the graph.
     */
    public static void createAndShowGui(List<Double> xData, List<Double> yData, String title, String xLabel, String yLabel) {
        GraphPlotter mainPanel = new GraphPlotter(xData, yData, title, xLabel, yLabel);
        mainPanel.setPreferredSize(new Dimension(800, 600));

        SwingUtilities.invokeLater(() -> {
            JFrame frame = new JFrame(title);
            frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
            frame.getContentPane().add(mainPanel);
            frame.pack();
            frame.setLocationRelativeTo(null);
            frame.setVisible(true);
        });
    }
}
