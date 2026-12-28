import kiriscope;
import std.stdio : writefln;
import std.exception : enforce;

void main(string[] args){
    enforce(args.length==3,"Usage: regions input.png output.png");
    auto rgba=readPNG(args[1]);
    auto gray=rgba.cvtColor(ColorConversion.rgbToGray);
    auto mask=gray.gaussianBlur(2,1.1).adaptiveMeanThreshold(7,4,true);
    foreach(y;0..mask.height)foreach(x;0..mask.width)
        if(!rgba[y,x,3])mask[y,x]=0;
    auto clean=mask.morphology(Morphology.open);
    auto components=clean.connectedComponents();
    foreach(r;components.regions){
        writefln("label=%d area=%d bounds=(%d,%d,%d,%d) center=(%.2f,%.2f)",
                 r.label,r.area,r.x,r.y,r.width,r.height,r.centerX,r.centerY);
    }
    clean.writePNG(args[2]);
}
