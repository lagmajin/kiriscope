import kiriscope;
import std.algorithm : clamp;
import std.conv : to;
import std.exception : enforce;
import std.stdio : writeln;

// Track one point across equally sized PNG frames. Keep the last accepted
// reference for recovery. Never use a prediction as an observation.
void main(string[] args) {
    enforce(args.length >= 5, "track x y frame0.png frame1.png [...]");
    auto anchor = Point(args[1].to!double, args[2].to!double);
    auto reference = loadPNG(args[3]).gray();
    auto filter = Kalman2D(anchor);
    bool lost;
    foreach (i, path; args[4..$]) {
        auto frame = loadPNG(path).gray();
        enforce(frame.width == reference.width && frame.height == reference.height,
                "Frame dimensions changed");
        auto predicted = filter.predict();
        FlowResult flow;
        if (!lost) flow = opticalFlow(reference, frame, [anchor])[0];
        auto measured = flow.position;
        if (!flow.found) {
            auto center = Point(anchor.x + clamp(predicted.x-anchor.x,-48.0,48.0),
                                anchor.y + clamp(predicted.y-anchor.y,-48.0,48.0));
            auto m = matchTemplate(reference, frame, anchor, center, filter.searchRadius);
            if (!m.found) {
                lost = true;
                writeln(i+1, ",lost");
                continue;
            }
            measured = m.position;
        }
        lost = false;
        filter.correct(measured);
        reference = frame;
        anchor = measured;
        writeln(i+1, flow.found ? ",flow," : ",match,", anchor.x, ",", anchor.y);
    }
}
