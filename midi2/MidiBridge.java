import java.io.*;
import java.nio.file.*;

public final class MidiBridge {
    public static void main(String[] a) throws Exception {
        if (a[0].equals("score")) {
            var score = ChaconneScore.read(Path.of(a[1]));
            for (String warning : score.warnings()) System.err.println(warning);
            try (var out = Files.newBufferedWriter(Path.of(a[2]))) {
                out.write(score.durationMillis() + "\n");
                for (var note : score.notes())
                    out.write(note.pitch()+" "+note.startMillis()+" "+note.endMillis()+"\n");
            }
        } else if (a[0].equals("audio")) {
            var graph = RingsBenchmark.loadGraph(Path.of(a[1]));
            int stimulus = Integer.parseInt(a[3]);
            var geo = Chaconne.Geometry.read(Path.of(a[2]),graph.ids(),stimulus);
            if (geo.located() != graph.size()) throw new IOException("Visualization requires coordinates for every neuron");
            byte[] seen = Files.readAllBytes(Path.of(a[4]));
            if (seen.length != graph.size()) throw new IOException("Invalid audible node mask");
            double max = 0;
            for (int i=0;i<seen.length;i++) if (seen[i]!=0) max=Math.max(max,geo.distance()[i]);
            ChaconneAudio.render(Path.of(a[5]),Path.of(a[6]),Integer.parseInt(a[7]),
                    0,127,geo.distance(),max,Double.parseDouble(a[8]),44100);
        } else throw new IllegalArgumentException("Expected score or audio");
    }
}
