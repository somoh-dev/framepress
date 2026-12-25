import io

import numpy as np
import pytest

from framepress import CorruptStream, Decoder, Encoder, bench, container, synth
from framepress.cli import main
from framepress.codec import DELTA, KEY
from framepress.video import VideoSource


@pytest.fixture(scope="module")
def clip():
    return list(synth.frames(8, 96, 64))


def test_decoder_matches_the_encoders_reference(clip):
    encoder, decoder = Encoder(40), Decoder(64, 96, 40)
    for frame in clip:
        decoder.decode(*encoder.encode(frame))
        for ours, theirs in zip(encoder._reference, decoder._reference):
            np.testing.assert_array_equal(ours, theirs)


def test_key_frames_follow_the_interval(clip):
    encoder = Encoder(key_interval=3)
    kinds = [encoder.encode(frame)[0] for frame in clip[:7]]
    assert kinds == [KEY, DELTA, DELTA, KEY, DELTA, DELTA, KEY]


def test_quality_trades_size_for_fidelity(clip):
    results = [bench.measure_codec(clip, quality) for quality in (10, 50, 90)]
    assert results == sorted(results)
    assert [psnr for _, psnr in results] == sorted(psnr for _, psnr in results)


def test_motion_search_saves_bits_on_a_pan(clip):
    assert bench.measure_codec(clip, 50)[0] < bench.measure_codec(clip, 50, search_range=0)[0]


@pytest.mark.parametrize("size", [(1, 1), (17, 33), (50, 70)])
def test_any_frame_size(size):
    image = np.random.default_rng(3).integers(0, 256, (*size, 3), dtype=np.uint8)
    encoder, decoder = Encoder(100), Decoder(*size, 100)
    for _ in range(2):
        assert decoder.decode(*encoder.encode(image)).shape == image.shape


@pytest.mark.parametrize("options", [{"quality": 0}, {"key_interval": 0}, {"search_range": 16}])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        Encoder(**options)


def test_delta_frame_needs_a_reference(clip):
    encoder = Encoder()
    encoder.encode(clip[0])
    with pytest.raises(CorruptStream):
        Decoder(64, 96, 50).decode(*encoder.encode(clip[1]))


def test_damaged_payloads_never_crash_the_decoder(clip):
    kind, payload = Encoder().encode(clip[0])
    rng = np.random.default_rng(4)
    for _ in range(100):
        damaged = bytearray(payload)
        damaged[rng.integers(len(damaged))] ^= 1 << rng.integers(8)
        try:
            Decoder(64, 96, 50).decode(kind, bytes(damaged))
        except CorruptStream:
            pass


def test_container_rejects_bad_files():
    header = container.Header(96, 64, 29.97, 1, 50)
    assert container.read_header(io.BytesIO(header.pack())) == header
    with pytest.raises(CorruptStream):
        container.read_header(io.BytesIO(b"nope" + header.pack()[4:]))
    with pytest.raises(CorruptStream):
        list(container.read_frames(io.BytesIO(b"\x00\xff\x00\x00\x00abc"), 1))


def test_command_line_roundtrip(tmp_path, capsys):
    source, packed, result = tmp_path / "in.avi", tmp_path / "clip.fpv", tmp_path / "out.avi"
    assert main(["demo", str(source), "--frames", "5"]) == 0
    assert main(["encode", str(source), str(packed), "-q", "70"]) == 0
    assert main(["decode", str(packed), str(result)]) == 0
    before, after = list(VideoSource(source)), list(VideoSource(result))
    assert len(before) == len(after) == 5
    assert bench.psnr(bench.squared_error(np.array(before), np.array(after))) > 30
    assert main(["decode", str(source), str(result)]) == 1
    assert "not an .fpv file" in capsys.readouterr().err
