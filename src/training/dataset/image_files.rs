//! The image files of a prepared dataset: linked or copied as they are, or downscaled to the short
//! side a run needs ([`prepare_image`]).

use anyhow::{Context, Result};
use std::path::Path;

/// Whether `path` is a JPEG (by its bytes: it starts with the SOI marker) that does not end with
/// the EOI marker: the one kind of image a trainer rewrites ("corrupt JPEG restored and saved").
/// Ultralytics does it through a temporary file and a rename (`_replace_image`, "so hard links to
/// the original are never modified", read in the installed 8.4.184), so the bytes behind a link
/// stay; such a file is still copied rather than linked, so no trainer version's way of writing it
/// back can ever reach another name of the file (the review export's, the dataset frame's, another
/// run's). An unreadable file is not one.
pub fn jpeg_without_end(path: &Path) -> bool {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let (mut head, mut tail) = ([0u8; 2], [0u8; 2]);
    let read = (|| -> std::io::Result<()> {
        f.read_exact(&mut head)?;
        f.seek(SeekFrom::End(-2))?;
        f.read_exact(&mut tail)
    })();
    read.is_ok() && head == [0xFF, 0xD8] && tail != [0xFF, 0xD9]
}

/// Hard-link `src` to `dst`, else copy it. A JPEG without its end marker is always copied
/// ([`jpeg_without_end`]): the trainer writes it back. `dst` must not exist
/// ([`crate::fsx::link_or_copy`]).
pub(super) fn link_or_copy(src: &Path, dst: &Path) -> Result<()> {
    let placed = if jpeg_without_end(src) {
        crate::fsx::copy_new(src, dst)
    } else {
        crate::fsx::link_or_copy(src, dst)
    };
    placed.with_context(|| format!("copying {} to {}", src.display(), dst.display()))
}

/// JPEG quality of a downscaled image ([`prepare_image`]): high enough that the re-encode adds
/// little to what the camera's own compression lost (4:4:4 chroma at 90 and above, the encoder's
/// rule).
pub const PREPARED_JPEG_QUALITY: u8 = 95;

/// The size of an image of `(w, h)` downscaled so its short side is `short`, the long side scaled
/// alike and rounded (at least 1); None when the short side is already at most `short` (never
/// upscaled) or a side is 0. Pure.
pub fn prepared_size((w, h): (u32, u32), short: u32) -> Option<(u32, u32)> {
    let min = w.min(h);
    if min == 0 || short == 0 || min <= short {
        return None;
    }
    let long = w.max(h);
    // Integer rounding of long * short / min (no float edge cases; fits u64).
    let scaled = (u64::from(long) * u64::from(short) * 2 + u64::from(min)) / (u64::from(min) * 2);
    let scaled = u32::try_from(scaled.max(1)).unwrap_or(u32::MAX);
    Some(if w <= h {
        (short, scaled)
    } else {
        (scaled, short)
    })
}

/// Which encoder [`prepare_image`] writes a file of this name with: JPEG or PNG by extension,
/// None for anything else (linked as it is).
fn prepared_format(name: &Path) -> Option<::image::ImageFormat> {
    let ext = name.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "jpg" | "jpeg" => Some(::image::ImageFormat::Jpeg),
        "png" => Some(::image::ImageFormat::Png),
        _ => None,
    }
}

/// Write the train / valid image `src` to `dst` with its short side at most `short`: a larger
/// image is decoded, downscaled ([`prepared_size`]; a separable Catmull-Rom convolution scaled to
/// the ratio, so it filters like an antialiased bicubic, sharper than bilinear without
/// Lanczos3's ringing around the bright edges of night and IR frames) and encoded as the format
/// its name says (JPEG at [`PREPARED_JPEG_QUALITY`], PNG lossless), through a temporary file in
/// the same folder and a rename; anything else (at or under the size, another format, a JPEG
/// whose EXIF orientation is not the identity, which the encoder would drop, a file that does not
/// decode) is linked or copied as it is. Returns the written size when it was downscaled, else None
/// (the source's).
pub fn prepare_image(src: &Path, dst: &Path, short: u32) -> Result<Option<(u32, u32)>> {
    let Some(format) = prepared_format(dst) else {
        link_or_copy(src, dst)?;
        return Ok(None);
    };
    let bytes = std::fs::read(src).with_context(|| format!("reading {}", src.display()))?;
    let (dims, oriented) = match format {
        ::image::ImageFormat::Jpeg => {
            use ::image::ImageDecoder;
            match ::image::codecs::jpeg::JpegDecoder::new(std::io::Cursor::new(&bytes)) {
                Ok(mut d) => {
                    let o = d
                        .orientation()
                        .unwrap_or(::image::metadata::Orientation::NoTransforms);
                    (
                        Some(d.dimensions()),
                        o != ::image::metadata::Orientation::NoTransforms,
                    )
                }
                Err(_) => (None, false),
            }
        }
        _ => (
            ::image::ImageReader::new(std::io::Cursor::new(&bytes))
                .with_guessed_format()
                .ok()
                .and_then(|r| r.into_dimensions().ok()),
            false,
        ),
    };
    // An unreadable header is linked too. The assembly then stops at the size it needs for the COCO
    // file and names the image, unless the source gave the size: then the trainer meets the damaged
    // file.
    let Some(size) = dims
        .filter(|_| !oriented)
        .and_then(|d| prepared_size(d, short))
    else {
        link_or_copy(src, dst)?;
        return Ok(None);
    };
    // A body that does not decode (or is over the decode limit) is linked for the trainer to judge.
    let Ok(img) = crate::image::decode(&bytes) else {
        link_or_copy(src, dst)?;
        return Ok(None);
    };
    let small = resize_rgb(&img, size)?;
    let out = match format {
        ::image::ImageFormat::Jpeg => crate::image::encode_jpeg(&small, PREPARED_JPEG_QUALITY)?,
        _ => {
            use ::image::ImageEncoder;
            let mut out = Vec::new();
            ::image::codecs::png::PngEncoder::new(&mut out)
                .write_image(
                    &small.rgb,
                    small.width,
                    small.height,
                    ::image::ExtendedColorType::Rgb8,
                )
                .context("encoding PNG")?;
            out
        }
    };
    write_renamed(dst, &out)?;
    Ok(Some(size))
}

/// `img` resized to `(w, h)` with the Catmull-Rom convolution ([`prepare_image`]).
fn resize_rgb(img: &crate::image::RgbImage, (w, h): (u32, u32)) -> Result<crate::image::RgbImage> {
    use fast_image_resize::images::{Image, ImageRef};
    use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
    let src = ImageRef::new(img.width, img.height, &img.rgb, PixelType::U8x3)
        .context("source image view")?;
    let mut dst = Image::new(w, h, PixelType::U8x3);
    Resizer::new()
        .resize(
            &src,
            &mut dst,
            &ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom)),
        )
        .context("resizing image")?;
    Ok(crate::image::RgbImage {
        width: w,
        height: h,
        rgb: dst.into_vec(),
    })
}

/// Write `bytes` to `path` through `.<name>.tmp` beside it and a rename, which waits for a program
/// that holds the new file for a moment ([`crate::fsx::rename_waiting`]): a crash never leaves a
/// half-written image under the name the lists give. Not synced: a training run cut off by a power cut
/// builds its folder again, and `train prepare` syncs the whole folder at its end ([`super::write()`]).
fn write_renamed(path: &Path, bytes: &[u8]) -> Result<()> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_default();
    let tmp = path.with_file_name(format!(".{name}.tmp"));
    let r = std::fs::write(&tmp, bytes).and_then(|()| crate::fsx::rename_waiting(&tmp, path));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r.with_context(|| format!("writing {}", path.display()))
}
