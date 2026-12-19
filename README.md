# AprilTag Reliability-Aware Soft-Decision & EAE Decoding (V2.4)

## Environment & Upstream Version Lock
- Setup Date: 2026-12-19 23:16
- Python: Python 3.13.4
- Upstream Repo: https://github.com/AprilRobotics/apriltag
- Upstream Commit: 8948f956fe271014948eeb87f7f9bbc25646fd0a
- tag36h11.c SHA256: 77A7EF2352234B88F62ADA4F53BC89432689577AC77AEA45CED899DDDEE874AA
- apriltag.c SHA256: 6768A0E4F69E05C2FC195822D87E4F65DD22DDEBCA49BE08E1FCEE5FB0790AB9
- Locked Packages: requirements_lock.txt

## pupil-apriltags Binding Inspection
```text
pupil-apriltags version: 1.0.4.post11
bindings.py path: D:\Coding and Information Theory Final Project\.venv\Lib\site-packages\pupil_apriltags\bindings.py
L107:         ("decode_sharpening", ctypes.c_double),
L272:     :param decode_sharpening: How much sharpening should be done to decoded images? This
L289:         decode_sharpening: float = 0.25,
L304:         self.params["decode_sharpening"] = decode_sharpening
L354:         self.libc.apriltag_detector_add_family_bits.restype = None
L359:             self.libc.apriltag_detector_add_family_bits(
L365:             self.libc.apriltag_detector_add_family_bits(
L371:             self.libc.apriltag_detector_add_family_bits(
L377:             self.libc.apriltag_detector_add_family_bits(
L383:             self.libc.apriltag_detector_add_family_bits(
L389:             self.libc.apriltag_detector_add_family_bits(
L395:             self.libc.apriltag_detector_add_family_bits(
L401:             self.libc.apriltag_detector_add_family_bits(
L414:         self.tag_detector_ptr.contents.decode_sharpening = int(
L415:             self.params["decode_sharpening"]
L594:         decode_sharpening=0.25,
```
### Summary of Confirmed `pupil-apriltags` Behavior
- Version: `1.0.4.post11`
- `tag36h11` `bits_corrected`: hardcoded to `2` (`bindings.py` L371–L373)
- `decode_sharpening`: cast via `int(self.params["decode_sharpening"])` (`bindings.py` L414–L415), truncating default `0.25` to `0`