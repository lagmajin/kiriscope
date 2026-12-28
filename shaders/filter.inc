// Shared integer math for GLSL, HLSL and CUDA. Input is 0x00BBGGRR.
FN int intensity(int x, int y) {
    x = clamp(x, 0, int(w)-1);
    y = clamp(y, 0, int(h)-1);
    uint p = src[uint(y)*w + uint(x)];
    return int((299u*(p&255u) + 587u*((p>>8)&255u) + 114u*(p>>16) + 500u)/1000u);
}

FN uint filterPixel(int x, int y) {
    int v = 0;
    if (sobel != 0u) {
        int dx = 0, dy = 0;
        for (int i = -1; i <= 1; ++i) {
            int k = i == 0 ? 2 : 1;
            dx += k*(intensity(x+1,y+i)-intensity(x-1,y+i));
            dy += k*(intensity(x+i,y+1)-intensity(x+i,y-1));
        }
        v = min(255, int(sqrt(float(dx*dx+dy*dy)) + 0.5));
    } else {
        v = intensity(x,y);
    }
    return (level == 256u ? uint(v) : (uint(v) > level ? 255u : 0u)) * 65793u;
}
