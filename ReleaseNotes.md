# QSVEnc Release Notes

## 8.42

- Speed up [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2).
- Fix combing remaining in 60p output of [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) due to a still-frame detection mismatch.
- Speed up [--vpp-nnedi](./QSVEncC_Options.en.md#--vpp-nnedi-param1value1param2value2), [--vpp-rtgmc](./QSVEncC_Options.en.md#--vpp-rtgmc-param1value1), and [--vpp-degrain](./QSVEncC_Options.en.md#--vpp-degrain-param1value1).
- Speed up Spline, Lanczos, and Gauss in [--vpp-resize](./QSVEncC_Options.en.md#--vpp-resize-string).
- Fix asymmetric interpolation weights when shrinking with bilinear in [--vpp-resize](./QSVEncC_Options.en.md#--vpp-resize-string).
- Fix lost center-pixel weight when shrinking with Lanczos in [--vpp-resize](./QSVEncC_Options.en.md#--vpp-resize-string).
- Fix truncation when converting resize results to integer, which prevented Jinc from outputting the maximum value. ( #356 )
- Fix correction direction and scene-change detection of [--vpp-stab](./QSVEncC_Options.en.md#--vpp-stab-param1value1param2value2), and process from motion estimation to correction on the GPU. ( #357 )
- Round OpenCL output to the specified bit depth, and align luma and chroma rounding of P010 raw output. ( #358 )
- Fix [--vpp-bm3d](./QSVEncC_Options.en.md#--vpp-bm3d-param1value1param2value2) rejecting 16-bit internal format. ( #355 )
- Limit OpenCL plane copy to the valid range after [--crop](./QSVEncC_Options.en.md#--crop-intintintint), preventing writes into the next line. ( #350 )
- Fix wrong chroma when [--avsw](./QSVEncC_Options.en.md#--avsw-string) is used with left [--crop](./QSVEncC_Options.en.md#--crop-intintintint) and a bit-depth change. ( #351 )
- Add AVX-512BW color conversion.
- Fix HDR10+ metadata being lost or shifted with denoise, frame drop, deinterlace, IVTC, and [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2). ( #352 )
- Support multiple HEVC SEI messages and temporal layers, distinguish HDR10+ from captions, and recognize HDR10+ version 0 on AV1. ( #353 ) by @teaching-droid
- Limit the timestamp check when copying HDR10+ to [--avhw](./QSVEncC_Options.en.md#--avhw). ( #354 ) by @teaching-droid
- Fix audio or subtitles being dropped on short videos when the output thread is delayed. ( #360 ) by @teaching-droid
- Synchronize output header and error state across threads, and reflect mux failure during shutdown in the exit code. ( #360 )
- On Linux, load libvsscript.so if the traditional VapourSynth library name is not found.
- On Linux, show combined QSV and VA-API device lists by number when auto-selecting.
- Speed up 1x DoG of [--vpp-anime4k-shader](./QSVEncC_Options.en.md#--vpp-anime4k-shader-param1value1param2value2).

## 8.41

- Speed up [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2).
- Add `prec` to [--vpp-nnedi](./QSVEncC_Options.en.md#--vpp-nnedi-param1value1param2value2) and use Intel Xe2+ XMX.
- Speed up [--vpp-nnedi](./QSVEncC_Options.en.md#--vpp-nnedi-param1value1param2value2), [--vpp-rtgmc](./QSVEncC_Options.en.md#--vpp-rtgmc-param1value1), and [--vpp-degrain](./QSVEncC_Options.en.md#--vpp-degrain-param1value1).
- Speed up [--vpp-bm3d](./QSVEncC_Options.en.md#--vpp-bm3d-param1value1param2value2).
- Add [--vpp-mosquitonr](./QSVEncC_Options.en.md#--vpp-mosquitonr-param1value1param2value2) to reduce mosquito noise around edges.
- Fix overflow of near-maximum values when converting 16-bit to lower bit depth.
- Fix crash when [--data-copy](./QSVEncC_Options.en.md#--data-copy-intstringintstring) is used with input that contains a tmcd track. ( NVEnc#829 )

## 8.40

- Add [--dhdr10-gen](./QSVEncC_Options.en.md#--dhdr10-gen-hevc-av1) to measure each frame and attach HDR10+.
- Add [--vpp-autolevels](./QSVEncC_Options.en.md#--vpp-autolevels-param1value1param2value2) to correct levels and gamma from luminance statistics of nearby frames.
- Support keyframe insertion at frame numbers and chapter positions with [--keyfile](./QSVEncC_Options.en.md#--keyfile-string) and [--key-on-chapter](./QSVEncC_Options.en.md#--key-on-chapter). ( #346 )
- Support setting display rotation metadata with [--video-disp-rotation](./QSVEncC_Options.en.md#--video-disp-rotation-autoclearint).
- Speed up motion search and FMCount readback in the default [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2).
- Fix temporary buffer allocation in [--vpp-fft3d](./QSVEncC_Options.en.md#--vpp-fft3d-param1value1param2value2).
- Fix [--vpp-fft3d](./QSVEncC_Options.en.md#--vpp-fft3d-param1value1param2value2) clamp to use an integer range.
- Fix stack corruption in the settings dump when many [--dynamic-rc](./QSVEncC_Options.en.md#--dynamic-rc-intintintintparam1value1param2value2) entries are used. ( #349 )
- Fix conversion of [--dynamic-rc](./QSVEncC_Options.en.md#--dynamic-rc-intintintintparam1value1param2value2) zones when passing them to [--parallel](./QSVEncC_Options.en.md#--parallel-int-or-string) chunks.
- Fix HDR10+ insertion together with [--aud](./QSVEncC_Options.en.md#--aud).
- Fix [--trim](./QSVEncC_Options.en.md#--trim-intintintintintint) start position on software decode.
- Handle an unspecified channel layout when copying PCM audio.
- Change where [--avoid-idle-clock](./QSVEncC_Options.en.md#--avoid-idle-clock-stringfloat) starts its dummy load.

## 8.39

- Add `bt2446a` and `bt2446a-preview` to `hdr2sdr` in [--vpp-colorspace](./QSVEncC_Options.en.md#--vpp-colorspace-param1value1param2value2).
- Speed up [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) when `ucf=on`.
- Speed up [--vpp-afs](./QSVEncC_Options.en.md#--vpp-afs-param1value1param2value2).
- Fix minor issues in [--vpp-afs](./QSVEncC_Options.en.md#--vpp-afs-param1value1param2value2).
- Update ffmpeg libraries to 9.1. -> [binaries and src](https://github.com/rigaya/ffmpeg_dlls_for_hwenc/releases/tag/20261124), [build_scripts](https://github.com/rigaya/build_scripts)
- Support libplacebo API 387.
- Fix MPEG-2 hardware decode dropping the first GOP. ( #340 )
- Fix MPEG-2 hardware decode taking a PTS from the remainder at the end of a packet.
- Fix video duration becoming 4x when [--parallel](./QSVEncC_Options.en.md#--parallel-int-or-string) is used with [--vpp-afs](./QSVEncC_Options.en.md#--vpp-afs-param1value1param2value2) and [--tcfile-in](./QSVEncC_Options.en.md#--tcfile-in-string), because timebase 1/4 was applied twice.
- Fix UYVY allocation failure in the Linux VA allocator. ( #342 ) by @antonkesy
- Fix [--dynamic-rc](./QSVEncC_Options.en.md#--dynamic-rc-intintintintparam1value1param2value2) re-initialization dropping color and VUI information. ( #343 ) by @antonkesy
- Fix a frame dropped when [--dynamic-rc](./QSVEncC_Options.en.md#--dynamic-rc-intintintintparam1value1param2value2) re-initialization returns a warning. ( #345 )
- Fix double free when VA initialization fails on Linux. ( #344 ) by @antonkesy
- Fix a race between [--audio-filter](./QSVEncC_Options.en.md#--audio-filter-intstringstring) re-initialization and the encode thread.
- Change AviUtl timestamp scaling from ceiling to nearest-integer rounding.

## 8.38

- Add preview of VPP filters. ( With [HWEncVppPreview](https://github.com/rigaya/HWEncVppPreview) )
- Add [--seek](./QSVEncC_Options.en.md#--seek-intintintint) support for avi/avs/vpy input.
- Improve [--vpp-colorspace](./QSVEncC_Options.en.md#--vpp-colorspace-param1value1param2value2) VUI output.
- Fix error when multiple [--vpp-colorspace](./QSVEncC_Options.en.md#--vpp-colorspace-param1value1param2value2) filters are chained.
- Fix [--vpp-colorspace](./QSVEncC_Options.en.md#--vpp-colorspace-param1value1param2value2) failing with no path when range and matrix (or similar) change in the same stage.
- [--vpp-afs](./QSVEncC_Options.en.md#--vpp-afs-param1value1param2value2) and [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) `mode=24` count output timestamps from the first input frame.
- Fix [--vpp-afs](./QSVEncC_Options.en.md#--vpp-afs-param1value1param2value2) timestamp drift with [--avsync](./QSVEncC_Options.en.md#--avsync-string) vfr and a custom [--timebase](./QSVEncC_Options.en.md#--timebase-intint).
- Fix GPU counter thread shutdown.
- On pipeline shutdown, release the OpenCL context before the D3D11 device.

## 8.37

- Fix failure to decode resolution-changing streams on Sandy Bridge/Ivy Bridge when using [--adapt-resolution](./QSVEncC_Options.en.md#--adapt-resolution-intxint).

## 8.36

- Fix old frames mixed in when using [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2).
- Speed up [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2).
- Run single-frame, multi-frame, and mask pre/post processing of [--vpp-onnx](./QSVEncC_Options.en.md#--vpp-onnx-param1value1param2value2) on the OpenCL path.
- Add [--vpp-vhs-restore](./QSVEncC_Options.en.md#--vpp-vhs-restore-param1value1param2value2). ( HWEnc-onnx-models#1 )

## 8.35

- Speed up reconstruction in [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) and [--vpp-rtgmc](./QSVEncC_Options.en.md#--vpp-rtgmc-param1value1).
- Speed up [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) when `ucf=on`.
- Reduce memory use of [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) and [--vpp-rtgmc](./QSVEncC_Options.en.md#--vpp-rtgmc-param1value1).
- Reduce CPU usage of [--opencl-task-threads](./QSVEncC_Options.en.md#--opencl-task-threads-autoint) 2.
- Fix encode failure on Linux when the iHD driver is in a non-standard location and QSV cannot be used. ( KonomiTV#301 )
- Fix encode failure when [--avhw](./QSVEncC_Options.en.md#--avhw) is specified with VA-API selected. ( KonomiTV#301 )
- Fix abnormal exit on interrupt.
- Fix [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) `mode=24,ucf=on` stopping output.
- Fix [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) `ucf=on` exiting with an error at the end of VFR/P24 output.
- Fix [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) 24p, UCF, and high bit-depth output stopping.

## 8.34

- Improve stability when the encoder is busy.

## 8.33

- Improve [--seek](./QSVEncC_Options.en.md#--seek-intintintint) and [--seekto](./QSVEncC_Options.en.md#--seekto-intintintint) accuracy on mpegts/mp4 input. ( #326, #328 )
- Improve [--trim](./QSVEncC_Options.en.md#--trim-intintintintintint) behavior on short mpegts videos. ( #330 )
- Sync the VPP output before [--ssim](./QSVEncC_Options.en.md#--ssim), [--psnr](./QSVEncC_Options.en.md#--psnr), or [--vmaf](./QSVEncC_Options.en.md#--vmaf-param1value1param2value2) reads it, fixing failures and wrong scores. ( #319 )
- Fix [--ssim](./QSVEncC_Options.en.md#--ssim) over 1.0 when the plane size is not a multiple of 4. ( #322 )
- Stop the encode with an error instead of dropping frames and exiting successfully when a task fails during pipeline flush. ( #320 )
- Fix [--avoid-idle-clock](./QSVEncC_Options.en.md#--avoid-idle-clock-stringfloat) waiting up to 5 seconds on exit.
- Wait 1 ms on encoder busy retry so CPU usage does not increase. ( #334 )
- Continue OpenCL processing on a VA decode-error report so trailing frames are not lost. ( #333 )
- Fix cases where the encoder waited 5 seconds before exiting. ( #332 )
- Fix error log output on Linux when IO statistics are unavailable. ( NVEnc#807 )
- Fix [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) output information to progressive, and inherit SAR for raw output.
- Speed up block analysis in [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2).
- Speed up the detail-reference blur in [--vpp-rtgmc-retouch](./QSVEncC_Options.en.md#--vpp-rtgmc-retouch-param1value1).

## 8.32

- Add VA-API encoding support on Linux. ([--backend](./QSVEncC_Options.en.md#--backend-autoqsvvaapi))
- Relax deb package dependencies so it can be installed on VA-API-only systems.
- Disable [--la-depth](./QSVEncC_Options.en.md#--la-depth-int) in ICQ mode. ICQ with LookaheadDepth can stall before encode starts on some Intel graphics drivers. ( #315 )
- Synchronize MFX VPP output before encode on Linux VA memory, fixing old frames mixed in by color conversion and same-format resize. ( #308 )
- Improve CPU utilization information on Linux systems.
- Fix TrueHD audio timestamp calculation.
- Optimize [--vpp-rtgmc](./QSVEncC_Options.en.md#--vpp-rtgmc-param1value1) search-prefilter. Exclude the repair path from the program when it is unused (about 8x), and inline it for profiles with small expansion.
- Reduce host sync waits in [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) so GPU submission stays continuous.
- Optimize motion search in [--vpp-degrain](./QSVEncC_Options.en.md#--vpp-degrain-param1value1).
- Reduce [--vpp-nnedi](./QSVEncC_Options.en.md#--vpp-nnedi-param1value1param2value2) output initialization to the kept field on processed planes.
- Use the subgroup predictor in [--vpp-nnedi](./QSVEncC_Options.en.md#--vpp-nnedi-param1value1param2value2) even when the auto-selected SIMD width is not 16 or 32.
- Deepen the encoder output queue so encode waits overlap filter processing.
- Fix missing completion events for interlaced [--vpp-resize](./QSVEncC_Options.en.md#--vpp-resize-string), and fix [--vpp-rtgmc-search-prefilter](./QSVEncC_Options.en.md#--vpp-rtgmc-search-prefilter-param1value1) `search_refine=3` producing 0 frames.

## 8.31

- Fix OpenCL interop failure when multiple Intel OpenCL platforms are present.
- Fix device-not-found platform search results being reported as errors when multiple Intel OpenCL platforms are present.
- Fix [--vpp-afs](./QSVEncC_Options.en.md#--vpp-afs-param1value1param2value2) failure on environments without `cl_khr_image2d_from_buffer`.
- Fix [--vpp-afs](./QSVEncC_Options.en.md#--vpp-afs-param1value1param2value2) non deterministic behaviour.
- Fix a crash on exit in [--vpp-afs](./QSVEncC_Options.en.md#--vpp-afs-param1value1param2value2) with YUV444.
- Fix pixel format conversion.
- Fix [--frames](./QSVEncC_Options.en.md#--frames-int) used together with [--trim](./QSVEncC_Options.en.md#--trim-intintintintintint) referring to the empty trim list just after initialization.
- Fix an out-of-bounds write at the end of a row in [--vpp-tweak](./QSVEncC_Options.en.md#--vpp-tweak-param1value1param2value2). ( #313 )

## 8.30

- Add [--vmaf](./QSVEncC_Options.en.md#--vmaf-param1value1param2value2) to calculate VMAF of the encoded video.
- Add RFF support to [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) mode=24/60.
- Separate D3D11 input OpenCL shared surfaces to prevent video corruption.
- Fix a race in subgroup reduction of [--vpp-afs](./QSVEncC_Options.en.md#--vpp-afs-param1value1param2value2).
- Fix [--vpp-onnx](./QSVEncC_Options.en.md#--vpp-onnx-param1value1param2value2) to reject non-OpenCL resize algorithms for `out_res=`.
- Speed up some VPP filters.
  - [--vpp-descale](./QSVEncC_Options.en.md#--vpp-descale-param1value1param2value2)
  - [--vpp-maa](./QSVEncC_Options.en.md#--vpp-maa-param1value1param2value2)
  - [--vpp-softlight](./QSVEncC_Options.en.md#--vpp-softlight-param1value1param2value2)
  - [--vpp-hqdn3d](./QSVEncC_Options.en.md#--vpp-hqdn3d-param1value1param2value2)

## 8.29

- Fix OpenCL VPP filters failing with [--output-csp](./QSVEncC_Options.en.md#--output-csp-string) yuv444. ( #311 )
- Speed up [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) mode=24.
- Fix issues with timestamp when using y4m reader.

## 8.28

- Support track exclusion with `!` for audio/subtitle/data selection ([--audio-copy](./QSVEncC_Options.en.md#--audio-copy-intstringintstring), [--audio-codec](./QSVEncC_Options.en.md#--audio-codec-intstringstringstringstringstringstring), [--sub-copy](./QSVEncC_Options.en.md#--sub-copy-intstringintstring), [--sub-codec](./QSVEncC_Options.en.md#--sub-codec-intstringstring), [--data-copy](./QSVEncC_Options.en.md#--data-copy-intstringintstring)). ( #305 )
- Fix [--vpp-deint-csp](./QSVEncC_Options.en.md#--vpp-deint-csp-string) input to preserve input bit depth.
- Fix P010 MFX VPP frame information.
- Fix raw (y4m) output of P010 surfaces as 10bit.
- Change the default of `libass_static` to false. ( #310 )
- Add new filter features and some filter fixes.
  - Add [--vpp-bm3d](./QSVEncC_Options.en.md#--vpp-bm3d-param1value1param2value2).
  - Add [--vpp-dehaze](./QSVEncC_Options.en.md#--vpp-dehaze-param1value1param2value2).
  - Add [--vpp-clahe](./QSVEncC_Options.en.md#--vpp-clahe-param1value1param2value2).
  - Add [--vpp-guidedfilter](./QSVEncC_Options.en.md#--vpp-guidedfilter-param1value1param2value2).
  - Add [--vpp-nnedi-upscale](./QSVEncC_Options.en.md#--vpp-nnedi-upscale-param1value1param2value2) (2x upscale by NNEDI).
  - Add area interpolation to [--vpp-resize](./QSVEncC_Options.en.md#--vpp-resize-string).
  - Add dpid (detail preserving downscaling) to [--vpp-resize](./QSVEncC_Options.en.md#--vpp-resize-string).
  - Add arbitrary frame rate conversion to [--vpp-rife-ov](./QSVEncC_Options.en.md#--vpp-rife-ov-param1value1param2value2).
  - Add 10bit input support to [--vpp-rife-ov](./QSVEncC_Options.en.md#--vpp-rife-ov-param1value1param2value2).
  - Add block interval parameter to [--vpp-deblock](./QSVEncC_Options.en.md#--vpp-deblock-param1value1param2value2).
  - Add vibrance adjustment to [--vpp-tweak](./QSVEncC_Options.en.md#--vpp-tweak-param1value1param2value2).
  - Add vignetting correction to [--vpp-lenscorrection](./QSVEncC_Options.en.md#--vpp-lenscorrection-param1value1param2value2).
  - Add light source color temperature `temperature=` to [--vpp-colorfix](./QSVEncC_Options.en.md#--vpp-colorfix-param1value1param2value2).
  - Extend [--timecode](./QSVEncC_Options.en.md#--timecode-string) output to raw output.
  - Fix [--vpp-resize](./QSVEncC_Options.en.md#--vpp-resize-string) sub-parameter parsing on OpenCL-only builds.
  - Fix missing last frames in [--vpp-rife-ov](./QSVEncC_Options.en.md#--vpp-rife-ov-param1value1param2value2) conversion.
  - Fix missing last frames in [--vpp-ivtc](./QSVEncC_Options.en.md#--vpp-ivtc-param1value1param2value2).

## 8.27

- Add frame durations to [--y4m-timestamp](./QSVEncC_Options.en.md#--y4m-timestamp) output and improve the default y4m input timebase.
- Fix disabling unsupported timestamp-based [--dynamic-rc](./QSVEncC_Options.en.md#--dynamic-rc-intintintintparam1value1param2value2) zones.
- Add timestamp range parameters `start-time` and `end-time` to [--dynamic-rc](./QSVEncC_Options.en.md#--dynamic-rc-intintintintparam1value1param2value2).
- Update ffmpeg libraries. -> [binaries and src](https://github.com/rigaya/ffmpeg_dlls_for_hwenc/releases/tag/20260812), [build_scripts](https://github.com/rigaya/build_scripts)
  - ffmpeg 8.0 -> 9.0.1
  - libvmaf 3.0.0 -> 3.2.0
  - libpng 1.6.50 -> 1.6.58
  - xz 5.8.2 -> 5.8.3
  - expat 2.7.1 -> 2.8.2
  - harfbuzz 11.4.4 -> 14.3.0
  - libunibreak 6.1 -> 7.0
  - libass 0.17.4 -> 0.17.5
  - lame 3.100 -> 4.0
  - libxml2 2.14.5 -> 2.15.3
  - libbluray 1.3.4 -> 1.5.0
  - libaribcaption 1.1.1 -> 1.1.2
  - libav1d 1.5.3 -> 1.5.4
  - libvpl 2.16.0 -> 2.17.0
  - nv-codec-headers 12.2.72.0 -> 13.1.15.0
  - glslang 15.4.0 -> 16.5.0
  - shaderc 2024.1 -> 2026.3
  - dovi_tool 2.3.1 -> 2.3.3
  - libjpeg-turbo 3.1.1 -> 3.2.0
  - lcms2 2.17 -> 2.19.1
  - vulkan-loader 1.3.295 -> 1.4.359
  - libplacebo 7.351.0 -> 7.360.1
  - vvenc 1.13.1 -> 1.14.0
  - svt-av1 3.1.0 -> 4.2.0
  - dovi_tool 2.3.1 -> 2.3.3
- Add fix for some vpp filters.
  - Fix double application of saturation coefficient in [--vpp-tweak](./QSVEncC_Options.en.md#--vpp-tweak-param1value1param2value2).
  - Fix LUT3D input domain handling in [--vpp-colorspace](./QSVEncC_Options.en.md#--vpp-colorspace-param1value1param2value2).
  - Fix interpolation of bilinear upscale in [--vpp-resize](./QSVEncC_Options.en.md#--vpp-resize-string).
  - Fix deblur strength parameter order in [--vpp-anime4k-shader](./QSVEncC_Options.en.md#--vpp-anime4k-shader-param1value1param2value2).
  - Fix sigma correction of Anime4K fast hierarchy in [--vpp-anime4k-shader](./QSVEncC_Options.en.md#--vpp-anime4k-shader-param1value1param2value2).
  - Change default resize of Anime4K out_res to spline16 in [--vpp-anime4k-shader](./QSVEncC_Options.en.md#--vpp-anime4k-shader-param1value1param2value2).
  - Speed up [--vpp-anime4k-shader](./QSVEncC_Options.en.md#--vpp-anime4k-shader-param1value1param2value2).

## 8.26

- Follow mid-stream input resolution changes.
- Add [--adapt-resolution](./QSVEncC_Options.en.md#--adapt-resolution-intxint) to set maximum mid-stream input resolution changes.
- Add support to track PMT change.
- Support language exclusion for audio/subtitle/data selection. ([--audio-copy](./QSVEncC_Options.en.md#--audio-copy-intstringintstring) / [--audio-codec](./QSVEncC_Options.en.md#--audio-codec-intstringstringstringstringstringstring) / [--sub-copy](./QSVEncC_Options.en.md#--sub-copy-intstringintstring) / [--sub-codec](./QSVEncC_Options.en.md#--sub-codec-intstringstring) / [--data-copy](./QSVEncC_Options.en.md#--data-copy-intstringintstring)) ( #305 )
- Support track exclusion with `!` for audio/subtitle/data selection.
- Add the new [--vpp-onnx-deint](./QSVEncC_Options.en.md#--vpp-onnx-deint-param1value1param2value2) CLI through the `onnx_deint_models.json` registered-model manifest.
- Improve memory retention of [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) and fix GPU memory growth of mode=24 on long encodes.
- Output mp4 trailer even if error has occurred.

## 8.25

- Update for QSVEnc.auo2 only.

## 8.24

- Change default AVSync to vfr to reduce audio desync on ts drop. ([--avsync](./QSVEncC_Options.en.md#--avsync-string))
- Fix cases where [--vpp-deinterlace](./QSVEncC_Options.en.md#--vpp-deinterlace-string) bob caused abnormal timestamps and aborted with an error.
- Improve mixed RFF handling in [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2).
- Fix output stall and timestamp of [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) mode=24.
- Speed up [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2)/[--vpp-degrain](./QSVEncC_Options.en.md#--vpp-degrain-param1value1).
- Fix chroma Degrain analysis in [--vpp-rtgmc](./QSVEncC_Options.en.md#--vpp-rtgmc-param1value1).
- Speed up [--vpp-onnx](./QSVEncC_Options.en.md#--vpp-onnx-param1value1param2value2)/[--vpp-rife-ov](./QSVEncC_Options.en.md#--vpp-rife-ov-param1value1param2value2) with zero-copy path.
- Support frames setting of registered models in [--vpp-onnx](./QSVEncC_Options.en.md#--vpp-onnx-param1value1param2value2).
- Fix crash when OpenCL output worker is disabled.
- Fix OpenCL frame pool issues.
- Support saving/restoring per-project output settings in AviUtl2.

## 8.23

- Add [--vpp-lenscorrection](./QSVEncC_Options.en.md#--vpp-lenscorrection-param1value1param2value2).
- Add [--vpp-v360](./QSVEncC_Options.en.md#--vpp-v360-param1value1param2value2).
- Add mask and frames options to [--vpp-onnx](./QSVEncC_Options.en.md#--vpp-onnx-param1value1param2value2).
- Add custom parameter to [--vpp-libplacebo-shader](./QSVEncC_Options.en.md#--vpp-libplacebo-shader-param1value1param2value2).
- Speed up [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2)/[--vpp-degrain](./QSVEncC_Options.en.md#--vpp-degrain-param1value1).
- Fix accuracy/behavior and speed up [--vpp-rtgmc](./QSVEncC_Options.en.md#--vpp-rtgmc-param1value1).
- Fix 10bit overflow in [--vpp-rtgmc](./QSVEncC_Options.en.md#--vpp-rtgmc-param1value1).
- Fix OpenCL output worker drain race.

## 8.22

- Support Windows named pipes.
- Improve precision of [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2).
- Speed up by OpenCL interop batch acquire/release and zero-copy cache of [--vpp-degrain](./QSVEncC_Options.en.md#--vpp-degrain-param1value1).
- Fix bob deinterlace stopping with mixed RFF.
- Normalize temporal difference width in [--vpp-yadif](./QSVEncC_Options.en.md#--vpp-yadif-param1value1).
- Fix temporal field reference in [--vpp-bwdif](./QSVEncC_Options.en.md#--vpp-bwdif-param1value1).
- Fix threshold scale in [--vpp-msharpen](./QSVEncC_Options.en.md#--vpp-msharpen-param1value1param2value2) and [--vpp-msmooth](./QSVEncC_Options.en.md#--vpp-msmooth-param1value1param2value2).
- Compare all blocks and planes in [--vpp-mpdecimate](./QSVEncC_Options.en.md#--vpp-mpdecimate-param1value1param2value2).
- Fix [--dynamic-rc](./QSVEncC_Options.en.md#--dynamic-rc-intintintintparam1value1param2value2) cqp=... parsing.
- Fix potential issues.

## 8.21

- Add multi thread OpenCL pipeline optimization. (--opencl-task-threads)
- Optimize [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) on long inputs.
- Add new features and fixes to vpp filters.
  - Add device=NPU to [--vpp-onnx](./QSVEncC_Options.en.md#--vpp-onnx-param1value1param2value2).
  - Add SDR to HDR model support to [--vpp-onnx](./QSVEncC_Options.en.md#--vpp-onnx-param1value1param2value2).
    - New model files can be downloaded from the link ( https://github.com/rigaya/HWEnc-onnx-models/releases ).
  - Add [--vpp-rife-ov](./QSVEncC_Options.en.md#--vpp-rife-ov-param1value1param2value2) OpenVINO RIFE v4.x frame interpolation filter.
  - Extend temporal parameters of [--vpp-fft3d](./QSVEncC_Options.en.md#--vpp-fft3d-param1value1param2value2).
  - Add temporal radius to [--vpp-knn](./QSVEncC_Options.en.md#--vpp-knn-param1value1param2value2).
  - Add planes option to [--vpp-nnedi](./QSVEncC_Options.en.md#--vpp-nnedi-param1value1param2value2).
  - Add keep option to [--vpp-mpdecimate](./QSVEncC_Options.en.md#--vpp-mpdecimate-param1value1param2value2).
  - Add effective source size option to [--vpp-descale](./QSVEncC_Options.en.md#--vpp-descale-param1value1param2value2).
  - Add chroma option to [--vpp-cas](./QSVEncC_Options.en.md#--vpp-cas-param1value1param2value2).
  - Add detailed parameters to [--vpp-hqdering](./QSVEncC_Options.en.md#--vpp-hqdering-param1value1param2value2).
  - Add coring and hue range options to [--vpp-tweak](./QSVEncC_Options.en.md#--vpp-tweak-param1value1param2value2).
  - Add nt/cthresh/combpel/scthresh parameters to [--vpp-ivtc](./QSVEncC_Options.en.md#--vpp-ivtc-param1value1param2value2).
  - Add interpolation method to [--vpp-curves](./QSVEncC_Options.en.md#--vpp-curves-param1value1param2value2) and fix all specification.
  - Fix seed and range clamp in [--vpp-deband](./QSVEncC_Options.en.md#--vpp-deband-param1value1param2value2).
  - Fix keep state management in [--vpp-mpdecimate](./QSVEncC_Options.en.md#--vpp-mpdecimate-param1value1param2value2).
  - Fix chroma processing in [--vpp-vinverse](./QSVEncC_Options.en.md#--vpp-vinverse-param1value1param2value2).
  - Fix Anime4K spline36 linear term in [--vpp-anime4k-shader](./QSVEncC_Options.en.md#--vpp-anime4k-shader-param1value1param2value2).
  - Fix libplacebo radius warning missing argument in [--vpp-libplacebo-shader](./QSVEncC_Options.en.md#--vpp-libplacebo-shader-param1value1param2value2).
  - Fix libplacebo deband grain application target in [--vpp-libplacebo-deband](./QSVEncC_Options.en.md#--vpp-libplacebo-deband-param1value1param2value2).
  - Fix colorspace LUT3D green axis scale output in [--vpp-colorspace](./QSVEncC_Options.en.md#--vpp-colorspace-param1value1param2value2).
  - Fix diff calculation grid height in [--vpp-decimate](./QSVEncC_Options.en.md#--vpp-decimate-param1value1param2value2).
  - Fix Y stride in comb detection grid of [--vpp-decomb](./QSVEncC_Options.en.md#--vpp-decomb-param1value1param2value2).
  - Fix chroma averaging in RGB to YUV420 conversion.
  - Fix multiple issues in denoise filters.

## 8.20

- Improve precision of [--vpp-finedehalo](./QSVEncC_Options.en.md#--vpp-finedehalo-param1value1param2value2).
- Clarify that [--vpp-finedehalo](./QSVEncC_Options.en.md#--vpp-finedehalo-param1value1param2value2) does not support interlaced input.
- Fix ghost artifacts in [--vpp-degrain](./QSVEncC_Options.en.md#--vpp-degrain-param1value1) with scene-change delayed output.
- Fix frame corruption in [--vpp-ivtc](./QSVEncC_Options.en.md#--vpp-ivtc-param1value1param2value2) expand/mixed path.
- Fix out-of-bounds luma read in [--vpp-anime4k-shader](./QSVEncC_Options.en.md#--vpp-anime4k-shader-param1value1param2value2) with YUV444 input.
- Fix duplicate frame detection in [--vpp-decimate](./QSVEncC_Options.en.md#--vpp-decimate-param1value1param2value2).
- Fix skipped output lines in [--vpp-nnedi](./QSVEncC_Options.en.md#--vpp-nnedi-param1value1param2value2) on Intel iGPUs.
- Fix boundary read in [--vpp-afs](./QSVEncC_Options.en.md#--vpp-afs-param1value1param2value2) map filter.
- Fix out-of-bounds write in [--vpp-subburn](./QSVEncC_Options.en.md#--vpp-subburn-param1value1param2value2) when subtitle position becomes negative.
- Fix [--vpp-deflicker](./QSVEncC_Options.en.md#--vpp-deflicker-param1value1param2value2) being permanently disabled after scene change.
- Fix infinite loop in AviSynth input audio track selection fallback.
- Fix LUT boundary clamp and spline coefficient reference in [--vpp-curves](./QSVEncC_Options.en.md#--vpp-curves-param1value1param2value2).
- Fix constant-luminance YUV to RGB conversion in [--vpp-colorspace](./QSVEncC_Options.en.md#--vpp-colorspace-param1value1param2value2).
- Fix multiple color conversion bugs in YUV444/NV24/RGB paths.

## 8.19

- Improve post-tr2 shimmer repair in [--vpp-rtgmc](./QSVEncC_Options.en.md#--vpp-rtgmc-param1value1).

## 8.18

- Add inference precision option `prec=auto/fp16/fp32` to [--vpp-onnx](./QSVEncC_Options.en.md#--vpp-onnx-param1value1param2value2).
- Add RAVU/NNEDI model family to [--vpp-onnx](./QSVEncC_Options.en.md#--vpp-onnx-param1value1param2value2) registry.
- Fix chroma degrain processing in [--vpp-rtgmc](./QSVEncC_Options.en.md#--vpp-rtgmc-param1value1).
- Fix source frame lookup after RFF expansion in [--vpp-rtgmc](./QSVEncC_Options.en.md#--vpp-rtgmc-param1value1).
- Fix AV1 not being able to decode in smoe cases from QSVEnc 8.16. ( #302 )
- Fix SIMD conversion from YUV444 to Y410.

## 8.17

- Add [--vpp-onnx](./QSVEncC_Options.en.md#--vpp-onnx-param1value1param2value2) OpenVINO-backed CNN filter with [--vpp-onnx-model-dir](./QSVEncC_Options.en.md#--vpp-onnx-model-dir-string) and models.json registry.
  - Model files can be downloaded from the link below.
    https://github.com/rigaya/HWEnc-onnx-models/releases

- Add [--vpp-anime4k-shader](./QSVEncC_Options.en.md#--vpp-anime4k-shader-param1value1param2value2) Anime4K v3.2 GLSL shader chain.
- Add nis, jinc36/jinc64/jinc144/jinc256 to [--vpp-resize](./QSVEncC_Options.en.md#--vpp-resize-string).
- Extend [--vpp-resize](./QSVEncC_Options.en.md#--vpp-resize-string) with lanczos5-8 and bicubic parameter options (b, c, mitchell / catmull-rom / hermite aliases).
- Apply field order specified by [--vpp-rtgmc](./QSVEncC_Options.en.md#--vpp-rtgmc-param1value1) order parameter to actual deinterlace.
- Support odd [--crop](./QSVEncC_Options.en.md#--crop-intintintint) when output resolution must be even.
- Fix [--vpp-nnedi](./QSVEncC_Options.en.md#--vpp-nnedi-param1value1param2value2) frame buffer not allocated properly.
- Fix [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) not properly using frame pool.

## 8.16

- Add [--vpp-softlight](./QSVEncC_Options.en.md#--vpp-softlight-param1value1param2value2) soft light filter.
- Add [--vpp-detailsharpen](./QSVEncC_Options.en.md#--vpp-detailsharpen-param1value1param2value2) detail sharpen filter.
- Auto disable enctools related option to workaround image corruption with 10bit HEVC FF + EncTools on iGPUs up to AlderLake.
- Auto disable [--fade-detect](./QSVEncC_Options.en.md#--fade-detect) in unstable environments. ( #301 )
- Optimize [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2), [--vpp-rtgmc](./QSVEncC_Options.en.md#--vpp-rtgmc-param1value1) and [--vpp-degrain](./QSVEncC_Options.en.md#--vpp-degrain-param1value1).
- Reduce GPU memory allocation of [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) and [--vpp-rtgmc](./QSVEncC_Options.en.md#--vpp-rtgmc-param1value1).
- Optimize [--vpp-edgelevel](./QSVEncC_Options.en.md#--vpp-edgelevel-param1value1param2value2), [--vpp-dehalo](./QSVEncC_Options.en.md#--vpp-dehalo-param1value1param2value2), and [--vpp-knn](./QSVEncC_Options.en.md#--vpp-knn-param1value1param2value2).
- Fix audio sync issue when input has negative pts from libavformat.
- Fix [--chromaloc](./QSVEncC_Options.en.md#--chromaloc-int-or-auto) not working as expected. ( #298 )

## 8.15

- Add [--vpp-nlmeans](./QSVEncC_Options.en.md#--vpp-nlmeans-param1value1param2value2) noise reduction filter.
- Add [--vpp-cas](./QSVEncC_Options.en.md#--vpp-cas-param1value1param2value2) contrast adaptive sharpening filter.
- Add [--vpp-descale](./QSVEncC_Options.en.md#--vpp-descale-param1value1param2value2) descale filter.
- Add FSR1 upscaling to [--vpp-resize](./QSVEncC_Options.en.md#--vpp-resize-string) (`algo=fsr1`).
- Add [--vpp-hqdn3d](./QSVEncC_Options.en.md#--vpp-hqdn3d-param1value1param2value2) hqdn3d noise reduction filter.
- Add [--vpp-vinverse](./QSVEncC_Options.en.md#--vpp-vinverse-param1value1param2value2) inverse telecine filter.
- Add [--vpp-stab](./QSVEncC_Options.en.md#--vpp-stab-param1value1param2value2) image stabilization filter.
- Add new options to [--vpp-msmooth](./QSVEncC_Options.en.md#--vpp-msmooth-param1value1param2value2) and [--vpp-msharpen](./QSVEncC_Options.en.md#--vpp-msharpen-param1value1param2value2).
- Reduce OpenCL memory usage for [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) and [--vpp-degrain](./QSVEncC_Options.en.md#--vpp-degrain-param1value1).
- Improve [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) processing.
- Fix scene change detection in [--vpp-deflicker](./QSVEncC_Options.en.md#--vpp-deflicker-param1value1param2value2).
- Fix auto detection budget in [--vpp-chromashift](./QSVEncC_Options.en.md#--vpp-chromashift-param1value1param2value2).
- Fix variance guard lock-in in [--vpp-colorfix](./QSVEncC_Options.en.md#--vpp-colorfix-param1value1param2value2).
- Fix ffmpeg (opus) encode error.

## 8.14

- Optimize [--vpp-rtgmc](./QSVEncC_Options.en.md#--vpp-rtgmc-param1value1param2value2).
- Add [--cl-perf-timeline](./QSVEncC_Options.en.md#--cl-perf-timeline) to display OpenCL kernel performance timeline.
- Add [--vpp-hqdering](./QSVEncC_Options.en.md#--vpp-hqdering-param1value1param2value2) high quality dering filter.
- Add [--vpp-finedehalo](./QSVEncC_Options.en.md#--vpp-finedehalo-param1value1param2value2) fine dehalo filter for anime content.
- Add [--vpp-deblock](./QSVEncC_Options.en.md#--vpp-deblock-param1value1param2value2) deblocking filter.
- Add [--vpp-chromashift](./QSVEncC_Options.en.md#--vpp-chromashift-param1value1param2value2) chroma-luma shift correction filter.
- Add [--vpp-colorfix](./QSVEncC_Options.en.md#--vpp-colorfix-param1value1param2value2) color adjustment filter.
- Add [--vpp-deflicker](./QSVEncC_Options.en.md#--vpp-deflicker-param1value1param2value2) deflicker filter.
- Add new options to [--vpp-ivtc](./QSVEncC_Options.en.md#--vpp-ivtc-param1value1param2value2), [--vpp-warpsharp](./QSVEncC_Options.en.md#--vpp-warpsharp-param1value1param2value2), [--vpp-msmooth](./QSVEncC_Options.en.md#--vpp-msmooth-param1value1param2value2), [--vpp-msharpen](./QSVEncC_Options.en.md#--vpp-msharpen-param1value1param2value2), and [--vpp-maa](./QSVEncC_Options.en.md#--vpp-maa-param1value1param2value2).

## 8.13

- Add [--vpp-kfm](./QSVEncC_Options.en.md#--vpp-kfm-param1value1param2value2) adaptive inverse telecine filter for 24/30/60 mixed VFR output.
- Add [--vpp-rtgmc](./QSVEncC_Options.en.md#--vpp-rtgmc-param1value1) high quality deinterlacer.
- Add [--vpp-degrain](./QSVEncC_Options.en.md#--vpp-degrain-param1value1) motion compensated degrain filter.
- Add gauss mode to [--vpp-resize](./QSVEncC_Options.en.md#--vpp-resize-string).
- Add [--vpp-deint-csp](./QSVEncC_Options.en.md#--vpp-deint-csp-string) to specify CSP for deinterlace filters.
- Update [--vpp-nnedi](./QSVEncC_Options.en.md#--vpp-nnedi-param1value1param2value2) with new implementation, which allows higher performance.
  - Please note that `prescreen` option values have now changed due to this update.
- Add [--cl-perf-dump](./QSVEncC_Options.en.md#--cl-perf-dump-dir) to dump OpenCL kernel performance and auto-generate report.
- Add [--ocloc-path](./QSVEncC_Options.en.md#--ocloc-path-path) which can be used to set ocloc path for which can be used for generating disasm when using [--cl-perf-dump](./QSVEncC_Options.en.md#--cl-perf-dump-dir).
- Improve OpenCL filter pipeline (required frame count, kernel routines).
- Avoid GPU hand when using HEVC + Bframes + LookaheadDepth with Intel Graphics Driver 32.0.101.8801.
- Add QSVEnc.auo settings for new VPP filters.

## 8.12

- Add [--vpp-maa](./QSVEncC_Options.en.md#--vpp-maa-param1value1param2value2) masked anti-aliasing filter for animated content.
- Update [--vpp-ivtc](./QSVEncC_Options.en.md#--vpp-ivtc-param1value1param2value2) processing.
- Fix possible freeze with [--vpp-ivtc](./QSVEncC_Options.en.md#--vpp-ivtc-param1value1param2value2).
- Speed up [--vpp-smooth](./QSVEncC_Options.en.md#--vpp-smooth-param1value1param2value2) with simd16. ( #288 )
- Speed up [--vpp-pmd](./QSVEncC_Options.en.md#--vpp-pmd-param1value1param2value2). ( #288 )
- Improve Linux support when using the Intel Xe kernel driver.
- Fix output failure when audio packets reached the muxer before the file header was written.
- Fix neroaacenc 2pass output in QSVEnc.auo.

## 8.11

- Add [--vpp-ivtc](./QSVEncC_Options.en.md#--vpp-ivtc-param1value1param2value2), including mixed mode. ( #289 )
- Add [--vpp-bwdif](./QSVEncC_Options.en.md#--vpp-bwdif-param1value1). ( #290 )
- Add QSVEnc.auo settings for [--vpp-ivtc](./QSVEncC_Options.en.md#--vpp-ivtc-param1value1param2value2), [--vpp-bwdif](./QSVEncC_Options.en.md#--vpp-bwdif-param1value1), [--vpp-msharpen](./QSVEncC_Options.en.md#--vpp-msharpen-param1value1param2value2), and [--vpp-msmooth](./QSVEncC_Options.en.md#--vpp-msmooth-param1value1param2value2).
- Fix libopus encoding for 5.1 / 7.1 channel layouts.
- Improve subtitle burn-in for Blu-ray and MPEG-TS inputs.

## 8.10

- Speedup [--vpp-unsharp](./QSVEncC_Options.en.md#--vpp-unsharp-param1value1param2value2). ( #288 )
- Speedup vpp-tweak by removing unnecessary pow() calls. ( #288 )
- Fix index calculation errors in [--vpp-knn](./QSVEncC_Options.en.md#--vpp-knn-param1value1param2value2). ( #288 )
- Fix index calculation errors in [--vpp-nlmeans](./QSVEncC_Options.en.md#--vpp-nlmeans-param1value1param2value2). ( #288 )
- Add sigmoid options to [--vpp-libplacebo-shader](./QSVEncC_Options.en.md#--vpp-libplacebo-shader-param1value1param2value2). ( #286 )
- Add input color space specification to [--vpp-libplacebo-shader](./QSVEncC_Options.en.md#--vpp-libplacebo-shader-param1value1param2value2). ( #286 )
- Add warning when using [--vpp-libplacebo-shader](./NVEncC_Options.en.md#--vpp-libplacebo-shader-param1value1param2value2) in res specification seems required. ( #286 )
- Automatically disable output thread when [--lowlatency](./QSVEncC_Options.en.md#--lowlatency) is specified.
- Optimize [--lowlatency](./QSVEncC_Options.en.md#--lowlatency) to reduce pipe latency.
- Add debug feature [--vpp-mfx-insert-clcopy](./QSVEncC_Options.en.md#--vpp-mfx-insert-clcopy-int) which will insert OpenCL copy if mfx vpp is th last of vpp pipeline.

## 8.09

- Add --vpp-msmooth and --vpp-msharpen filters. ( #283 )
- Allow building without libass.
- Enable static linking of libplacebo and libvmaf.
- Enable building and running VMAF on Linux.
- Prepare AviSynthPlus/vapoursynth headers in meson.build. ( #285 )

## 8.08

- Add more vpy reader error messages. ( #284 )

## 8.07

- Query VPP capabilities separately for 8-bit and 10-bit pixel formats. ( #174, #278 )
- Improve detection of multi-channel audio channel layouts.

## 8.06

- Fix DTS:X (dtsx) track not being copyable. ( #256 )

## 8.05

- Update libvpl to 2.16.
- Allow per-channel bitrate specification for audio encoding. ([--audio-bitrate](./QSVEncC_Options.en.md#--audio-bitrate-intstringint))
- Add option to write encoder command to muxer metadata. ([--muxer-add-cmd](./QSVEncC_Options.en.md#--muxer-add-cmd))
- Add legacy mode to [--vpp-denoise](./QSVEncC_Options.en.md#--vpp-denoise-int-or-param1value1param2value2) and fix error exit on some environments.
- Auto-disable repartition-check when not supported by the hardware.
- Improve RGB processing handling.
- Linux build will now not require ffmpeg lib packages as dependencies, and change to ffmpeg 8.0 libs.
- Fix vapoursynth reader corrupted in Linux systems.
- Fix encoding failing with SIGPIPE(141) on Linux multi GPU systems. 

## 8.04

- Add support for Vapoursynth API V4.
- Add option to encode only when input audio codec differs from codec specified by [--audio-codec](./QSVEncC_Options.en.md#--audio-codec-intstringstringstringstringstringstring). ([--audio-encode-other-codec-only](./QSVEncC_Options.en.md#--audio-encode-other-codec-only))

## 8.03

- Fix [--qp-offset](./QSVEncC_Options.en.md#--qp-offset-intintint) not working for AV1. ( #273 )
- Fix error when encoding H.264 to RTMP/FLV output.
- Fix mkv not created when encoding with [-c](./QSVEncC_Options.en.md#-c---codec-string) av_libsvtav1.
- Work around OpenCL driver issue on Linux Intel iGPU where read_imageui caused "undefined reference to __spirv_ImageSampleExplicitLod_Ruint4" error on runtime compile.
- Fix build error on Arch Linux. ( #276 )

## 8.02

- Add option to fallback to 8bit encoding when 10bit encoding is not supported by the hardware.([--fallback-bitdepth](./QSVEncC_Options.en.md#--fallback-bitdepth))

## 8.01

- Avoid unintended fps values when front of input file is corrupted.
- Improve handling when input files have negative pts.
- Improve quality of burned in subtitles in [--vpp-subburn](./QSVEncC_Options.en.md#--vpp-subburn-param1value1param2value2) processing by changing libass initialization method.
- Improve progress indicator when using [--parallel](./QSVEncC_Options.en.md#--parallel-int-or-param1value1param2value2).
- Add support for using [--parallel](./QSVEncC_Options.en.md#--parallel-int-or-param1value1param2value2) with multiple pipes.
- Update libass.dll
  - libass 0.9.0 -> 0.17.4 (x64), 0.14.0 (x86)
  - harfbuzz 11.4.4 (new)
  - libunibreak 6.1 (new)
- Update rpm build environment to fedora41.

## 8.00

- Update libvpl to 2.15.
  - Add options for mfx_ai_superres in [--vpp-resize](./QSVEncC_Options.en.md#--vpp-resize-string). (superres-mode, superres-algo)
    Note: superres-mode does not seem to work at this time.
- Add feature to use filters with avcodec encoders.
  - Available with ```-c av_xxx```
    Example: [-c](./QSVEncC_Options.en.md#-c---codec-string) av_libsvtav1 [--avcodec-prms](./QSVEncC_Options.en.md#--avcodec-prms-string) "preset=6,crf=30,svtav1-params=enable-variance-boost=1:variance-boost-strength=2"
    Other usable options include av_libvvenc, av_libvpx-vp9, etc.
- Add QSVEnc.auo2 with official support for AviUtl2.
- Update ffmpeg libraries. (Windows)
  - ffmpeg 7.1+ (20240822) -> 8.0
  - libpng 1.6.44 -> 1.6.50
  - expat 2.6.2 -> 2.7.1
  - fribidi 1.0.11 -> 1.0.16
  - libogg 1.3.5 -> 1.3.6
  - libxml2 2.12.6 -> 2.14.5
  - libvpl 2.13.0 -> 2.15.0
  - libvpx 1.14.1 -> 1.15.2
  - dav1d 1.4.3 -> 1.5.1
  - libxxhash 0.8.2 -> 0.8.3
  - glslang 15.0.0 -> 15.4.0
  - dovi_tool 2.1.2 -> 2.3.1
  - libjpeg-turbo 2.1.0 -> 3.1.1
  - lcms2 2.16 -> 2.17
  - zimg 3.0.5 -> 3.0.6
  - libplacebo 7.349.0 -> 7.351.0
  - libsvtav1 3.1.0 (new!) x64 only
  - libvvenc 1.13.1 (new!) x64 only
  - Remove mmt/tlv patch

## 7.94

- Fix framerate not set properly with --avhw/--avsw when reading mpeg2 ts files. 

## 7.93

- Updates for QSVEnc.auo (AviUtl/AviUtl2 plugin).

## 7.92

- Adjust default maximum GOP length for AV1 to be a multiple of gop-ref-dist.
- Change several options to let the driver handle by default.

## 7.91

- Fix 10-bit processing in [--vpp-afs](./QSVEncC_Options.en.md#--vpp-afs-param1value1param2value2).
- Improve precision of [--vpp-afs](./QSVEncC_Options.en.md#--vpp-afs-param1value1param2value2).
- Add option to explicitly specify field pattern in [--vpp-deinterlace](./QSVEncC_Options.en.md#--vpp-deinterlace-string).
- Fix incorrect frame rate when outputting in y4m format with raw output.
- Fix processing sometimes stopping during raw output.
- Add support for [--option-file](./QSVEncC_Options.en.md#--option-file-string) on Linux.
- Fix handling when end is omitted in [--dynamic-rc](./QSVEncC_Options.en.md#--dynamic-rc-intintintintparam1value1param2value2).

## 7.90

- Add support for combining [--output-format](./QSVEncC_Options.en.md#--output-format-string) with ```-c raw```. ( #257 )
  Now supports cases like ```-c raw --output-format nut```.
- Fix black/white processing in 10-bit depth for [--vpp-edgelevel](./QSVEncC_Options.en.md#--vpp-edgelevel-param1value1param2value2).
- Improve interlace detection when using [--avsw](./QSVEncC_Options.en.md#--avsw-string).


## 7.89

- Fixed an issue with [--vpp-decimate](./QSVEncC_Options.en.md#--vpp-decimate-param1value1param2value2) where timestamp and duration of frames became incorrect due to improper handling of the final frame's timing.
- Improved handling of [--avoid-idle-clock](./QSVEncC_Options.en.md#--avoid-idle-clock-string) auto during parallel encoding ([--parallel](./QSVEncC_Options.en.md#--parallel-int-or-param1value1param2value2)).

## 7.88

- Fix ```--check-features``` not working on Linux systmes from QSVEnc 7.86. ( #253 )

## 7.87

- Add ```inverse_tone_mapping``` option to [--vpp-libplacebo-tonemapping](./QSVEncC_Options.en.md#--vpp-libplacebo-tonemapping-param1value1param2value2). ( #250 )
- Fix GPU selection defaulting to the first GPU when performance counter information is not available. ( #248 )
- Add AI-based frame interpolation filter to double the frame rate. ([--vpp-ai-frameinterp](./QSVEncC_Options.en.md#--vpp-ai-frameinterp-param1value1param2value2), #215, #237)
- Adjust log output format.

## 7.86

- Use thread pool to prevent unlimited OpenCL build threads.
- Improve VBV buffer size log display for AV1. ( #249 )
- Improve stability of [--parallel](./QSVEncC_Options.en.md#--parallel-int-or-param1value1param2value2). ( #248 )
- Add ```gpu_select``` to [--log-level](./QSVEncC_Options.en.md#--log-level-string) to show GPU auto selection status.
- Fix error when using ```st2094-10``` and ```st2094-40``` for ```tonemapping_function``` in [--vpp-libplacebo-tonemapping](./QSVEncC_Options.en.md#--vpp-libplacebo-tonemapping-param1value1param2value2). ( #252 )

## 7.85

- Improve audio and video synchronization to achieve more uniform mixing when muxing with subtitles or data tracks.
- Improve invalid input data hadling to avoid freeze when "failed to run h264_mp4toannexb bitstream filter" error occurs. ( #246 )
  Now properly exits with error.
- Add support for uyvy as input color format.
- Automatically disable --parallel when number of encoders is 1 when using ```--parallel auto```. ( #247 )

## 7.84

- Add parallel encoding feature with file splitting. ([--parallel](./QSVEncC_Options.en.md#--parallel-int-or-param1value1param2value2))
- Add support for ISO 639-2 T-codes in language code specification.
- Continue processing even when DirectX11/Vulkan initialization fails.
- Fix timestamps occasionally becoming incorrect when using --seek with certain input files.
- Fix [--qp-min](./QSVEncC_Options.en.md#--qp-min-int) and [--qp-max](./QSVEncC_Options.en.md#--qp-max-int) not being set properly when only one of them is specified.
- Avoid unnecessary Dolby Vision RPU conversion.
- Fix error when using [--vpp-deinterlace](./QSVEncC_Options.en.md#--vpp-deinterlace-string) bob, where two frames with pts=0 were generated when the first frame was progressive with RFF.
- Add ```libmfx1``` package as dependency in Ubuntu 24.04 deb package.

## 7.83

- Fix [--dolby-vision-rpu](./QSVEncC_Options.en.md#--dolby-vision-rpu-string) in AV1 encoding.

## 7.82

- Fix some codecs not being able to decode with [--avsw](./QSVEncC_Options.en.md#--avsw) since version 7.80.
- Add options 10.0, 10.1, 10.2, 10.4 to [--dolby-vision-profile](./QSVEncC_Options.en.md#--dolby-vision-profile-string-hevc-av1).
- Fix [--dolby-vision-profile](./QSVEncC_Options.en.md#--dolby-vision-profile-string-hevc-av1) not working with inputs other than avhw/avsw.
- Improve hw device detection on Linux environments with multiple Intel GPUs.

## 7.81

- - Fix --avsw not working in QSVEnc 7.80.

## 7.80

- Fix chromaloc not written properly when writing into container format.

## 7.79

- Fix some case that audio not being able to play when writing to mkv using --audio-copy.

## 7.78

- Avoid width field in mp4 Track Header Box getting 0 when SAR is undefined.

## 7.77

- Fix some of the parameters of [--vpp-libplacebo-tonemapping](./QSVEncC_Options.en.md#--vpp-libplacebo-tonemapping-param1value1param2value2) not working properly.
- Fix [--trim](./QSVEncC_Options.en.md#--trim-intintintintintint) being offset for a few frames when input file is a "cut" file (which does not start from key frame) and is coded using OpenGOP.

## 7.76

- Fix --dolby-vision-rpu from file (not copy) corrupted from QSVEnc 7.74. ( #228 )
- Improve auto GPU select of --device auto (=default), to select unused device more accurately in multi GPU environment. ( #225 )
- Slightly improve process startup speed by running file input and device initialization in parallel.

## 7.75

- Fix [--dolby-vision-rpu](./QSVEncC_Options.en.md#--dolby-vision-rpu-string-hevc-av1) causing error from QSVEnc 7.74 when reading rpu file.
- Fix wrong parsing of ```grain_y``` and ```grain_c``` for [--vpp-libplacebo-deband](./QSVEncC_Options.en.md#--vpp-libplacebo-deband-param1value1param2value2).
- Now [--dolby-vision-rpu](./QSVEncC_Options.en.md#--dolby-vision-rpu-string-hevc-av1) and [--dhdr10-info](./QSVEncC_Options.en.md#--dhdr10-info-string-hevc-av1) can be used together.

## 7.74

- Remove rate control mode limitation for [--dolby-vision-rpu](./QSVEncC_Options.en.md#--dolby-vision-rpu-string-hevc-av1). ( #222 )
- Fix invalid value not returning error when using [--dolby-vision-profile](./QSVEncC_Options.en.md#--dolby-vision-profile-string-hevc-av1). ( #222 )
- Add option to set active area offsets to 0 for dolby vision rpu metadata. ( [--dolby-vision-rpu-prm crop](./QSVEncC_Options.en.md#--dolby-vision-rpu-prm-param1value1param2value2), #222 )
- Change log behavior.

## 7.73

- Improve encode performance when using [--dolby-vision-rpu copy](./QSVEncC_Options.en.md#--dolby-vision-rpu-copy-hevc-av1) for a long input file. ( #216 )
  Previously, the encode speed kept on going slower when using [--dolby-vision-rpu](./QSVEncC_Options.en.md#--dolby-vision-rpu-copy-hevc-av1) copy, but now encode speed should be stable.
- Fix muxer error copying PGS subtitles (using [--sub-copy](./QSVEncC_Options.en.md#--sub-copy-intstringintstring)) when the input has unsorted subtitle packets.
  Now is able to avoid "Application provided invalid, non monotonically increasing dts to muxer" error.
- Improve AV1 output when using --dhdr10-info.

## 7.72

- Changed implementation of [--dhdr10-info](./QSVEncC_Options.en.md#--dhdr10-info-string-hevc-av1) to work on Linux. ( #216 )
  Changed to use [libhdr10plus](https://github.com/quietvoid/hdr10plus_tool) instead of hdr10plus_gen.exe.
- Fixed [--dhdr10-info](./QSVEncC_Options.en.md#--dhdr10-info-string-hevc-av1) not working on raw output. ( #216 )
- Fixed crush when [--dolby-vision-rpu](./QSVEncC_Options.en.md#--dolby-vision-rpu-string-hevc-av1) is specified when there is no dovi in the input file. ( #216 )
- Fix input SAR not passed to output in QSVEnc 7.71.

## 7.71

- Add custom shader filter using libplacebo. ([--vpp-libplaceo-shader](./QSVEncC_Options.en.md#--vpp-libplacebo-shader-param1value1param2value2))
- Add deband filter by libplacebo. ([--vpp-libplacebo-deband](./QSVEncC_Options.en.md#--vpp-libplacebo-deband-param1value1param2value2))
- Add tone mapping filter by libplacebo. ([--vpp-libplacebo-tonemapping](./QSVEncC_Options.en.md#--vpp-libplacebo-tonemapping-param1value1param2value2))
- Fix memory leak when using the resize filter by libplacebo ([--vpp-resize](./QSVEncC_Options.en.md#--vpp-resize-string) libplacebo-xxx).
- Now [--dolby-vision-rpu copy](./QSVEncC_Options.en.md#--dolby-vision-rpu-copy-hevc-av1) will automatically convert to dolby vision profile 8 when input files is dolby vision profile 7 using libdovi.
- Fix [--dhdr10-info](./QSVEncC_Options.en.md#--dhdr10-info-string-hevc-av1) not working. ( #216 )

## 7.70

- Update [libvpl](https://github.com/intel/libvpl) to support API 2.13.
- Add [libplacebo](https://code.videolan.org/videolan/libplacebo) resize filters for Windows x64 build ([--vpp-resize](./QSVEncC_Options.en.md#--vpp-resize-string)).
- Update ffmpeg libraries. (Windows)
  - ffmpeg 7.0 -> 20240822
  - dav1d 1.4.1 -> 1.4.3
  - libvpl 2.11.0 -> 2.12.0
  - libvpx 2.14.0
  - Add MMT/TLV demuxer patch to support mmts files.
- Fix help of --vpp-smooth showing wrong value range for qp option.
