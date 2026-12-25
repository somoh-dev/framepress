# framepress

A small video codec written from scratch in Python and NumPy. It compresses ordinary video files to its own `.fpv` format using motion compensation, a block transform and entropy coding, and decodes them again.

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

1. **Colour.** Frames are converted to YCbCr, and the two colour planes are stored at half resolution.
2. **Prediction.** Most frames are predicted from the previous decoded frame. Each 16×16 block searches for the best match nearby and stores a motion vector. A key frame, coded on its own, is inserted at a fixed interval.
3. **Transform.** What the prediction missed is split into 8×8 blocks and run through a DCT, which gathers most of the energy in a few coefficients.
4. **Quantisation.** Coefficients are divided and rounded, more coarsely at high frequencies. This is the only step controlled by the quality setting.
5. **Entropy coding.** Runs of zeros and the remaining values are packed with canonical Huffman codes, built separately for each frame.

The encoder also decodes every frame it writes and predicts from that result, so both sides stay in step and errors do not build up.

## Results

![PSNR against bits per pixel for framepress and JPEG](docs/rate-distortion.png)

Measured with `framepress bench` on the generated clip (60 frames, 320×240). "JPEG per frame" compresses each frame as a separate JPEG.

- At 33 dB, framepress needs roughly 60% fewer bits than JPEG.
- Turning off the motion search shows how much of that comes from following movement.
- The advantage disappears at around 36 dB. By then most of the bits go to sensor-like noise, which cannot be predicted from the previous frame.

The clip is synthetic and its steady pan suits motion compensation, so expect different numbers on real footage.

## Limitations

- Motion vectors are whole pixels, up to 15 in each direction.
- There is no deblocking filter, so block edges show at low quality.
- It is built to be readable, not to compete with H.264 in speed or compression.

## Code

| Module | Purpose |
|---|---|
| `codec.py` | Encoder and decoder for whole frames |
| `motion.py` | Motion search and prediction |
| `transform.py` | DCT and quantisation |
| `coefficients.py`, `huffman.py`, `bitio.py` | From coefficients to bits and back |
| `container.py` | The `.fpv` file format |
| `bench.py`, `synth.py` | Measurements and the generated test clip |

Run the tests with `pip install -e ".[dev]"` and `pytest`.
