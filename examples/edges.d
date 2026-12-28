import kiriscope;
import std.exception : enforce;

void main(string[] args) {
    enforce(args.length == 3, "Usage: edges input.png output.png");
    auto magnitude = loadPNG(args[1]).gray().blur(1.2).edges();
    magnitude.threshold(magnitude.otsuLevel()).savePNG(args[2]);
}
