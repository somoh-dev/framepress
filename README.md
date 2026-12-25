# framepress

A small video codec (coder-decoder: a program that compresses video and unpacks it again), written from scratch in Python and NumPy.

Video files are large, but most of what they contain is repetition: one frame looks almost like the next. framepress stores what changes between frames instead of every full picture, and saves the result in its own `.fpv` format.

![The same frame uncompressed, at quality 60 and at quality 15](docs/comparison.png)

## Usage

```sh
git clone https://github.com/PersiskaPrinsen/framepress.git
cd framepress
pip install -e ".[plot]"

framepress demo clip.avi                    # generate a test clip
framepress encode clip.avi clip.fpv -q 50   # compress it
framepress decode clip.fpv result.avi       # turn it back into a video
framepress bench clip.avi --plot curve.png  # measure size against quality
```

Any video OpenCV can read works as input. Audio is not kept.

## How it works

1. **Colour.** Each frame is split into one brightness channel (Y) and two colour channels (Cb and Cr), a format known as YCbCr. The eye is less sensitive to detail in colour than in brightness, so the colour channels are stored at half the width and height.
2. **Prediction.** Most frames are predicted from the previous decoded frame. Each 16×16 block searches for the best match nearby and stores how far it moved, called a motion vector. A key frame, which does not depend on any other frame, is inserted at a fixed interval.
3. **Transform.** What the prediction missed is split into 8×8 blocks and run through a discrete cosine transform (DCT). It describes each block as a mix of smooth and detailed patterns, and usually only a few of those numbers (coefficients) matter.
4. **Quantisation.** The coefficients are rounded, more coarsely for fine detail, so that many become zero. This loses some quality, and the quality setting controls how much.
5. **Entropy coding.** Runs of zeros and the remaining values are packed with Huffman codes, which give common values short codes and rare values long ones. Nothing is lost in this step.

The encoder also decodes every frame it writes and predicts from that result, so both sides stay in step and errors do not build up.

## Results

![PSNR against bits per pixel for framepress and JPEG](docs/rate-distortion.png)

Measured with `framepress bench` on the generated clip (60 frames, 320×240). "JPEG per frame" compresses each frame as a separate image in JPEG, the common photo format.

The chart uses two measures:

- **Bits per pixel** is how much storage each pixel takes on average. Lower means a smaller file.
- **PSNR** (peak signal-to-noise ratio) is how close the result is to the original, in decibels (dB). Higher is better.

What it shows:

- At 33 dB, framepress needs roughly 60% fewer bits than JPEG.
- Turning off the motion search shows how much of that comes from following movement.
- The advantage disappears at around 36 dB. By then most of the bits go to sensor-like noise, which cannot be predicted from the previous frame.

The clip is synthetic and its steady pan suits motion compensation, so expect different numbers on real footage.

## Limitations

- Motion vectors are whole pixels, up to 15 in each direction.
- Nothing smooths the edges between blocks, so they show at low quality.
- It is built to be readable, not to compete with H.264, the format behind much of today's online video, in speed or compression.

## Code

| Module | Purpose |
|---|---|
| `codec.py` | Encoder and decoder for whole frames |
| `motion.py` | Motion search and prediction |
| `transform.py` | Discrete cosine transform and quantisation |
| `coefficients.py`, `huffman.py`, `bitio.py` | From coefficients to bits and back |
| `container.py` | The `.fpv` file format |
| `bench.py`, `synth.py` | Measurements and the generated test clip |

Run the tests with `pip install -e ".[dev]"` and `pytest`.
