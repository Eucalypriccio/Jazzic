from __future__ import annotations

import base64
import binascii
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

try:
    from Crypto.Cipher import AES
except ImportError as exc:  # pragma: no cover - dependency error
    raise ImportError("pycryptodome is required") from exc

CORE_KEY = bytes(
    [
        0x68,
        0x7A,
        0x48,
        0x52,
        0x41,
        0x6D,
        0x73,
        0x6F,
        0x35,
        0x6B,
        0x49,
        0x6E,
        0x62,
        0x61,
        0x78,
        0x57,
    ]
)
MODIFY_KEY = bytes(
    [
        0x23,
        0x31,
        0x34,
        0x6C,
        0x6A,
        0x6B,
        0x5F,
        0x21,
        0x5C,
        0x5D,
        0x26,
        0x30,
        0x55,
        0x3C,
        0x27,
        0x28,
    ]
)
PNG_HEADER = b"\x89PNG\r\n\x1a\n"


@dataclass
class NeteaseMusicMetadata:
    name: str = ""
    album: str = ""
    artist: str = ""
    duration: int = 0
    bitrate: int = 0
    format: str = ""

    @staticmethod
    def from_json(raw: dict) -> "NeteaseMusicMetadata":
        name = raw.get("musicName", "") or ""
        album = raw.get("album", "") or ""

        artist_parts = []
        for artist in raw.get("artist", []) or []:
            if isinstance(artist, list) and artist:
                artist_parts.append(str(artist[0]))
        artist_str = "/".join(artist_parts)

        return NeteaseMusicMetadata(
            name=name,
            album=album,
            artist=artist_str,
            duration=int(raw.get("duration", 0) or 0),
            bitrate=int(raw.get("bitrate", 0) or 0),
            format=str(raw.get("format", "") or ""),
        )


class NeteaseCrypt:
    def __init__(self, path: str | Path) -> None:
        self.filepath = Path(path)
        self._file = self.filepath.open("rb")
        self.dump_filepath: Optional[Path] = None
        self.format: Optional[str] = None
        self.image_data: bytes = b""
        self.metadata: Optional[NeteaseMusicMetadata] = None
        self._key_box = [0] * 256

        self._init_from_file()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()

    def _init_from_file(self) -> None:
        if not self._is_ncm_file():
            raise ValueError("Not netease protected file")

        if len(self._file.read(2)) != 2:
            raise ValueError("Can't seek file")

        key_len = self._read_uint32()
        if key_len <= 0:
            raise ValueError("Broken NCM file")

        key_data = bytearray(self._read_exact(key_len))
        for i in range(key_len):
            key_data[i] ^= 0x64

        key_raw = bytes(key_data)
        key_dec = _aes_ecb_decrypt(CORE_KEY, key_raw)
        if len(key_dec) < 17:
            raise ValueError("Broken NCM file")

        self._build_key_box(key_dec[17:])

        meta_len = self._read_uint32()
        if meta_len > 0:
            self._read_metadata(meta_len)
        else:
            self.metadata = None

        self._file.seek(5, 1)
        cover_frame_len = self._read_uint32()
        image_len = self._read_uint32()
        if image_len > 0:
            self.image_data = self._read_exact(image_len)
        else:
            self.image_data = b""

        skip_len = cover_frame_len - image_len
        if skip_len > 0:
            self._file.seek(skip_len, 1)

    def dump(self, output_dir: str | Path | None = None) -> Path:
        output_root = None
        if output_dir:
            output_root = Path(output_dir)
            output_root.mkdir(parents=True, exist_ok=True)

        if output_root is None:
            self.dump_filepath = self.filepath
        else:
            self.dump_filepath = output_root / self.filepath.name

        output = None
        while True:
            chunk = self._file.read(0x8000)
            if not chunk:
                break

            data = bytearray(chunk)
            for i in range(len(data)):
                j = (i + 1) & 0xFF
                data[i] ^= self._key_box[
                    (
                        self._key_box[j]
                        + self._key_box[(self._key_box[j] + j) & 0xFF]
                    )
                    & 0xFF
                ]

            if output is None:
                if data[:3] == b"ID3":
                    self.format = "mp3"
                    self.dump_filepath = self.dump_filepath.with_suffix(".mp3")
                else:
                    self.format = "flac"
                    self.dump_filepath = self.dump_filepath.with_suffix(".flac")
                output = self.dump_filepath.open("wb")

            output.write(data)

        if output is not None:
            output.flush()
            output.close()

        if self.dump_filepath is None:
            raise ValueError("Dump failed")

        return self.dump_filepath

    def fix_metadata(self) -> None:
        if self.dump_filepath is None or self.format is None:
            raise ValueError("dump() must be called before fix_metadata()")

        if self.format == "mp3":
            self._fix_mp3_metadata()
        elif self.format == "flac":
            self._fix_flac_metadata()

    def _fix_mp3_metadata(self) -> None:
        from mutagen.id3 import APIC, ID3, ID3NoHeaderError, TALB, TIT2, TPE1

        try:
            tags = ID3(self.dump_filepath)
        except ID3NoHeaderError:
            tags = ID3()

        if self.metadata is not None:
            if self.metadata.name:
                tags.delall("TIT2")
                tags.add(TIT2(encoding=3, text=self.metadata.name))
            if self.metadata.artist:
                tags.delall("TPE1")
                tags.add(TPE1(encoding=3, text=self.metadata.artist))
            if self.metadata.album:
                tags.delall("TALB")
                tags.add(TALB(encoding=3, text=self.metadata.album))

        if self.image_data:
            tags.delall("APIC")
            tags.add(
                APIC(
                    encoding=3,
                    mime=_mime_type(self.image_data),
                    type=3,
                    desc="",
                    data=self.image_data,
                )
            )

        tags.save(self.dump_filepath)

    def _fix_flac_metadata(self) -> None:
        from mutagen.flac import FLAC, Picture

        audio = FLAC(self.dump_filepath)

        if self.metadata is not None:
            if self.metadata.name:
                audio["title"] = self.metadata.name
            if self.metadata.artist:
                audio["artist"] = self.metadata.artist
            if self.metadata.album:
                audio["album"] = self.metadata.album

        if self.image_data:
            picture = Picture()
            picture.type = 3
            picture.mime = _mime_type(self.image_data)
            picture.data = self.image_data
            if audio.pictures:
                audio.clear_pictures()
            audio.add_picture(picture)

        audio.save()

    def _read_metadata(self, meta_len: int) -> None:
        raw = bytearray(self._read_exact(meta_len))
        for i in range(meta_len):
            raw[i] ^= 0x63

        swap = bytes(raw[22:])
        try:
            decoded = base64.b64decode(swap)
        except (ValueError, binascii.Error):
            self.metadata = None
            return

        if not decoded:
            self.metadata = None
            return

        decrypted = _aes_ecb_decrypt(MODIFY_KEY, decoded)
        payload = decrypted[6:]

        try:
            meta_json = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.metadata = None
            return

        self.metadata = NeteaseMusicMetadata.from_json(meta_json)

    def _read_exact(self, size: int) -> bytes:
        data = self._file.read(size)
        if len(data) != size:
            raise ValueError("Can't read file")
        return data

    def _read_uint32(self) -> int:
        return struct.unpack("<I", self._read_exact(4))[0]

    def _is_ncm_file(self) -> bool:
        header = self._read_exact(8)
        return header == b"CTENFDAM"

    def _build_key_box(self, key: bytes) -> None:
        for i in range(256):
            self._key_box[i] = i

        swap = 0
        c = 0
        last_byte = 0
        key_offset = 0
        key_len = len(key)

        for i in range(256):
            swap = self._key_box[i]
            c = (swap + last_byte + key[key_offset]) & 0xFF
            key_offset += 1
            if key_offset >= key_len:
                key_offset = 0
            self._key_box[i] = self._key_box[c]
            self._key_box[c] = swap
            last_byte = c


def _aes_ecb_decrypt(key: bytes, data: bytes) -> bytes:
    if len(data) % 16 != 0:
        raise ValueError("Invalid AES block length")
    cipher = AES.new(key, AES.MODE_ECB)
    decrypted = cipher.decrypt(data)
    pad = decrypted[-1]
    if pad > 16:
        pad = 0
    return decrypted[:-pad] if pad else decrypted


def _mime_type(data: bytes) -> str:
    if data.startswith(PNG_HEADER):
        return "image/png"
    return "image/jpeg"
