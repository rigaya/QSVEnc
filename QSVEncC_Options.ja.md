
# QSVEncC オプションリスト <!-- omit in toc -->

- [コマンドラインの例](#コマンドラインの例)
  - [基本的なコマンドの表記](#基本的なコマンドの表記)
  - [もっと実用的なコマンド](#もっと実用的なコマンド)
    - [hwデコードを使用する例](#hwデコードを使用する例)
    - [hwデコードを使用する例 (インタレ保持)](#hwデコードを使用する例-インタレ保持)
    - [avs(Avisynth)の例 (avsやvpyはvfw経由でも読み込み可能です)](#avsavisynthの例-avsやvpyはvfw経由でも読み込み可能です)
    - [パイプ利用の例](#パイプ利用の例)
    - [ffmpegからパイプ渡し](#ffmpegからパイプ渡し)
    - [ffmpegから映像と音声を両方パイプ渡したい](#ffmpegから映像と音声を両方パイプ渡したい)
    - [ffmpegにQSEncCでのフィルタ処理の結果を渡したい](#ffmpegにqsvenccでのフィルタ処理の結果を渡したい)
    - [可能な限り入力ファイルから音声・字幕・metadataなどをコピーする](#可能な限り入力ファイルから音声字幕metadataなどをコピーする)
    - [raw H.264/ESのmux](#raw-h264esのmux)
- [オプションの指定方法](#オプションの指定方法)
- [表示系オプション](#表示系オプション)
  - [-h,-? --help](#-h----help)
  - [-v, --version](#-v---version)
  - [--option-list](#--option-list)
  - [--check-hw](#--check-hw)
  - [--check-lib](#--check-lib)
  - [--check-impl](#--check-impl)
  - [--check-features](#--check-features)
  - [--check-features-html \[\<string\>\]](#--check-features-html-string)
  - [--check-environment](#--check-environment)
  - [--check-device](#--check-device)
  - [--check-clinfo](#--check-clinfo)
  - [--check-codecs, --check-decoders, --check-encoders](#--check-codecs---check-decoders---check-encoders)
  - [--check-profiles \<string\>](#--check-profiles-string)
  - [--check-formats](#--check-formats)
  - [--check-protocols](#--check-protocols)
  - [--check-avdevices](#--check-avdevices)
  - [--check-filters](#--check-filters)
  - [--check-avversion](#--check-avversion)
- [エンコードの基本的なオプション](#エンコードの基本的なオプション)
  - [--backend \<auto|qsv|vaapi\>](#--backend-autoqsvvaapi)
  - [-d, --device \<string\> or \<int\>](#-d---device-string-or-int)
  - [-c, --codec \<string\>](#-c---codec-string)
  - [-o, --output \<string\>](#-o---output-string)
  - [-i, --input \<string\>](#-i---input-string)
  - [--raw](#--raw)
  - [--y4m](#--y4m)
  - [--avi](#--avi)
  - [--avs](#--avs)
  - [--vpy](#--vpy)
  - [--vpy-mt](#--vpy-mt)
  - [--avsw \[\<string\>\]](#--avsw-string)
  - [--avhw](#--avhw)
  - [--interlace \<string\>](#--interlace-string)
  - [--crop \<int\>,\<int\>,\<int\>,\<int\>](#--crop-intintintint)
  - [--frames \<int\>](#--frames-int)
  - [--fps \<int\>/\<int\> or \<float\>](#--fps-intint-or-float)
  - [--input-res \<int\>x\<int\>](#--input-res-intxint)
  - [--output-res \<int\>x\<int\>\[,\<string\>=\<string\>\]](#--output-res-intxintstringstring)
  - [--input-csp \<string\>](#--input-csp-string)
  - [--output-csp \<string\>](#--output-csp-string)
  - [--output-depth \<int\>](#--output-depth-int)
- [エンコードモードのオプション](#エンコードモードのオプション)
  - [--icq \<int\> (ICQ, 固定品質モード: デフォルト 23)](#--icq-int-icq-固定品質モード-デフォルト-23)
  - [--la-icq \<int\> (LA-ICQ, 先行探索付き固定品質モード: デフォルト 23)](#--la-icq-int-la-icq-先行探索付き固定品質モード-デフォルト-23)
  - [--cqp \<int\> or \<int\>:\<int\>:\<int\>　(CQP, 固定量子化量)](#--cqp-int-or-intintintcqp-固定量子化量)
  - [--cbr \<int\>  (CBR, 固定ビットレート)](#--cbr-int--cbr-固定ビットレート)
  - [--vbr \<int\>  (VBR, 可変ビットレート)](#--vbr-int--vbr-可変ビットレート)
  - [--avbr \<int\> (AVBR, 適応的可変ビットレート)](#--avbr-int-avbr-適応的可変ビットレート)
  - [--la \<int\>   (LA, 先行探索レート制御, lookahead)](#--la-int---la-先行探索レート制御-lookahead)
  - [--la-hrd \<int\> (LA-HRD, 先行探索レート制御 (HRD互換), lookahead)](#--la-hrd-int-la-hrd-先行探索レート制御-hrd互換-lookahead)
  - [--vcm \<int\> (VCM, ビデオ会議モード)](#--vcm-int-vcm-ビデオ会議モード)
  - [--qvbr \<int\>, --qvbr-q \<int\> (QVBR, 品質ベース可変ビットレート)](#--qvbr-int---qvbr-q-int-qvbr-品質ベース可変ビットレート)
  - [--qvbr-qualityで指定した品質(デフォルト 23)をベースに、--qvbrで指定したビットレートでエンコードを行う。](#--qvbr-qualityで指定した品質デフォルト-23をベースに--qvbrで指定したビットレートでエンコードを行う)
  - [--fallback-rc](#--fallback-rc)
  - [--workaround-hevc10bit-enctools / --no-workaround-hevc10bit-enctools](#--workaround-hevc10bit-enctools----no-workaround-hevc10bit-enctools)
- [フレームバッファのオプション](#フレームバッファのオプション)
  - [--disable-d3d (Win)](#--disable-d3d-win)
  - [--disable-va (Linux)](#--disable-va-linux)
  - [--d3d](#--d3d)
  - [--d3d9](#--d3d9)
  - [--d3d11](#--d3d11)
  - [--va](#--va)
- [その他のオプション](#その他のオプション)
  - [--function-mode \<string\>](#--function-mode-string)
  - [--fixed-func](#--fixed-func)
  - [--hyper-mode \<string\>](#--hyper-mode-string)
  - [--max-bitrate \<int\>](#--max-bitrate-int)
  - [--vbv-bufsize \<int\>](#--vbv-bufsize-int)
  - [--qvbr-quality \<int\>](#--qvbr-quality-int)
  - [--avbr-unitsize \<int\>](#--avbr-unitsize-int)
  - [--qp-min \<int\> or \<int\>:\<int\>:\<int\>](#--qp-min-int-or-intintint)
  - [--qp-max \<int\> or \<int\>:\<int\>:\<int\>](#--qp-max-int-or-intintint)
  - [--qp-offset \<int\>\[:\<int\>\]\[:\<int\>\]...](#--qp-offset-intintint)
  - [-u, --quality \<string\>](#-u---quality-string)
  - [--dynamic-rc \<int\>:\<int\>:\<int\>\<int\>,\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\],...](#--dynamic-rc-intintintintparam1value1param2value2)
  - [--la-depth \<int\>](#--la-depth-int)
  - [--la-window-size \<int\> 0(自動)](#--la-window-size-int-0自動)
  - [--la-quality \<string\>](#--la-quality-string)
  - [--tune \<string\>\[,\<string\>\]...](#--tune-stringstring)
  - [--scenario-info \<string\>](#--scenario-info-string)
  - [--extbrc](#--extbrc)
  - [--mbbrc](#--mbbrc)
  - [--i-adapt](#--i-adapt)
  - [--b-adapt](#--b-adapt)
  - [--strict-gop](#--strict-gop)
  - [--gop-len \<int\>](#--gop-len-int)
  - [--open-gop](#--open-gop)
  - [-b, --bframes \<int\> \[H.264/HEVC/MPEG2\]](#-b---bframes-int-h264hevcmpeg2)
  - [--gop-ref-dist \<int\>](#--gop-ref-dist-int)
  - [--ref \<int\>](#--ref-int)
  - [--b-pyramid](#--b-pyramid)
  - [--weightb](#--weightb)
  - [--weightp](#--weightp)
  - [--direct-bias-adjust](#--direct-bias-adjust)
  - [--adapt-ref](#--adapt-ref)
  - [--adapt-ltr](#--adapt-ltr)
  - [--adapt-cqm](#--adapt-cqm)
  - [--mv-scaling \<string\>](#--mv-scaling-string)
  - [--fade-detect](#--fade-detect)
  - [--slices \<int\>](#--slices-int)
  - [--level \<string\>](#--level-string)
  - [--profile \<string\>](#--profile-string)
  - [--tier \<string\>](#--tier-string)
  - [--sar \<int\>:\<int\>](#--sar-intint)
  - [--dar \<int\>:\<int\>](#--dar-intint)
  - [--colorrange \<string\>](#--colorrange-string)
  - [--videoformat \<string\>](#--videoformat-string)
  - [--colormatrix \<string\>](#--colormatrix-string)
  - [--colorprim \<string\>](#--colorprim-string)
  - [--transfer \<string\>](#--transfer-string)
  - [--chromaloc \<int\> or "auto"](#--chromaloc-int-or-auto)
  - [--max-cll \<int\>,\<int\> or "copy" \[HEVC, AV1\]](#--max-cll-intint-or-copy-hevc-av1)
  - [--master-display \<string\> or "copy" \[HEVC, AV1\]](#--master-display-string-or-copy-hevc-av1)
  - [--atc-sei \<string\> or \<int\> \[HEVCのみ\]](#--atc-sei-string-or-int-hevcのみ)
  - [--dhdr10-info \<string\> \[HEVC, AV1\]](#--dhdr10-info-string-hevc-av1)
  - [--dhdr10-info copy \[HEVC, AV1\]](#--dhdr10-info-copy-hevc-av1)
  - [--dhdr10-gen \[HEVC, AV1\]](#--dhdr10-gen-hevc-av1)
  - [--dolby-vision-profile \<string\> \[HEVC, AV1\]](#--dolby-vision-profile-string-hevc-av1)
  - [--dolby-vision-rpu \<string\> \[HEVC, AV1\]](#--dolby-vision-rpu-string-hevc-av1)
  - [--dolby-vision-rpu copy \[HEVC, AV1\]](#--dolby-vision-rpu-copy-hevc-av1)
  - [--dolby-vision-rpu-prm \<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...](#--dolby-vision-rpu-prm-param1value1param2value2)
  - [--aud](#--aud)
  - [--pic-struct](#--pic-struct)
  - [--buf-period](#--buf-period)
  - [--repeat-headers](#--repeat-headers)
  - [--no-repeat-headers](#--no-repeat-headers)
  - [--bluray \[H.264のみ\]](#--bluray-h264のみ)
  - [--repartition-check](#--repartition-check)
  - [--trellis \<string\> \[H.264のみ\]](#--trellis-string-h264のみ)
  - [--intra-refresh-cycle \<int\>](#--intra-refresh-cycle-int)
  - [--max-framesize \<int\>](#--max-framesize-int)
  - [--max-framesize-i \<int\>](#--max-framesize-i-int)
  - [--max-framesize-p \<int\>](#--max-framesize-p-int)
  - [--no-deblock](#--no-deblock)
  - [--tskip](#--tskip)
  - [--sao \<string\>](#--sao-string)
  - [--ctu \<int\>](#--ctu-int)
  - [--hevc-gpb](#--hevc-gpb)
  - [--no-hevc-gpb](#--no-hevc-gpb)
  - [--tile-row \<int\>](#--tile-row-int)
  - [--tile-col \<int\>](#--tile-col-int)
  - [--ssim](#--ssim)
  - [--psnr](#--psnr)
  - [--vmaf [\<param1\>=\<value1\>][,\<param2\>=\<value2\>]...](#--vmaf-param1value1param2value2)
  - [--no-vmaf](#--no-vmaf)
- [入出力 / 音声 / 字幕などのオプション](#入出力--音声--字幕などのオプション)
  - [--input-analyze \<float\>](#--input-analyze-float)
  - [--input-probesize \<int\>](#--input-probesize-int)
  - [--trim \<int\>:\<int\>\[,\<int\>:\<int\>\]\[,\<int\>:\<int\>\]...](#--trim-intintintintintint)
  - [--seek \[\[\<int\>:\]\<int\>:\]\<int\>\[.\<int\>\]](#--seek-intintintint)
  - [--seekto \[\[\<int\>:\]\<int\>:\]\<int\>\[.\<int\>\]](#--seekto-intintintint)
  - [--input-format \<string\>](#--input-format-string)
  - [-f, --output-format \<string\>](#-f---output-format-string)
  - [--y4m-timestamp](#--y4m-timestamp)
  - [--video-track \<int\>](#--video-track-int)
  - [--video-streamid \<int\>](#--video-streamid-int)
  - [--video-tag \<string\>](#--video-tag-string)
  - [--video-metadata \[\<int\>?\]\<string\> or \[\<int\>?\]\<string\>=\<string\>](#--video-metadata-intstring-or-intstringstring)
  - [--video-disp-rotation \<auto\|clear\|int\>](#--video-disp-rotation-autoclearint)
  - [--avcodec-prms \<string\>](#--avcodec-prms-string)
  - [--audio-copy \[\<int/string\>;\[,\<int/string\>\]...\]](#--audio-copy-intstringintstring)
  - [--audio-codec \[\[\<int/string\>?\]\<string\>\[:\<string\>=\<string\>\[,\<string\>=\<string\>\]...\]...\]](#--audio-codec-intstringstringstringstringstringstring)
  - [--audio-encode-other-codec-only](#--audio-encode-other-codec-only)
  - [--audio-bitrate \[\<int/string\>?\]\<int\> or \[\<int/string\>?\]\<string\>:\<int\>\[,\<string\>:\<int\>\]\[,...\]](#--audio-bitrate-intstringint-or-intstringstringintstringint)
  - [--audio-quality \[\<int/string\>?\]\<int\>](#--audio-quality-intstringint)
  - [--audio-profile \[\<int/string\>?\]\<string\>](#--audio-profile-intstringstring)
  - [--audio-stream \[\<int/string\>?\]{\<string1\>}\[:\<string2\>\]](#--audio-stream-intstringstring1string2)
  - [--audio-samplerate \[\<int/string\>?\]\<int\>](#--audio-samplerate-intstringint)
  - [--audio-resampler \<string\>](#--audio-resampler-string)
  - [--audio-delay \[\<int/string\>?\]\<float\>](#--audio-delay-intstringfloat)
  - [--audio-file \[\<int\>\]\[\<string\>?\]\<string\>](#--audio-file-intstringstring)
  - [--audio-filter \[\<int/string\>?\]\<string\>](#--audio-filter-intstringstring)
  - [--audio-disposition \[\<int/string\>?\]\<string\>\[,\<string\>\]\[\]...](#--audio-disposition-intstringstringstring)
  - [--audio-metadata \[\<int/string\>?\]\<string\> or \[\<int/string\>?\]\<string\>=\<string\>](#--audio-metadata-intstringstring-or-intstringstringstring)
  - [--audio-bsf \[\<int/string\>?\]\<string\>](#--audio-bsf-intstringstring)
  - [--audio-ignore-decode-error \<int\>](#--audio-ignore-decode-error-int)
  - [--audio-source \<string\>\[:\[{\<int\>?}\]\[;\<param1\>=\<value1\>...\]/\[\]...\]](#--audio-source-stringintparam1value1)
  - [--chapter \<string\>](#--chapter-string)
  - [--chapter-copy](#--chapter-copy)
  - [--chapter-no-trim](#--chapter-no-trim)
  - [--key-on-chapter](#--key-on-chapter)
  - [--keyfile \<string\>](#--keyfile-string)
  - [--sub-source \<string\>\[:{\<int\>?}\[;\<param1\>=\<value1\>\]...\]...](#--sub-source-stringintparam1value1)
  - [--sub-copy \[\<int/string\>;\[,\<int/string\>\]...\]](#--sub-copy-intstringintstring)
  - [--sub-codec \[\[\<int/string\>?\]\<string\>\]](#--sub-codec-intstringstring)
  - [--sub-disposition \[\<int/string\>?\]\<string\>\[,\<string\>\]\[\]...](#--sub-disposition-intstringstringstring)
  - [--sub-metadata \[\<int/string\>?\]\<string\> or \[\<int/string\>?\]\<string\>=\<string\>](#--sub-metadata-intstringstring-or-intstringstringstring)
  - [--sub-bsf \[\<int/string\>?\]\<string\>](#--sub-bsf-intstringstring)
  - [--data-copy \[\<int/string\>\[,\<int/string\>\]...\]](#--data-copy-intstringintstring)
  - [--attachment-copy \[\<int\>\[,\<int\>\]...\]](#--attachment-copy-intint)
  - [--attachment-source \<string\>\[:{\<int\>?}\[;\<param1\>=\<value1\>\]...\]...](#--attachment-source-stringintparam1value1)
  - [--input-option \<string1\>:\<string2\>](#--input-option-string1string2)
  - [-m, --mux-option \<string1\>:\<string2\>](#-m---mux-option-string1string2)
  - [--metadata \<string\> or \<string\>=\<string\>](#--metadata-string-or-stringstring)
  - [--avsync \<string\>](#--avsync-string)
  - [--timestamp-passthrough](#--timestamp-passthrough)
  - [--muxer-add-cmd](#--muxer-add-cmd)
  - [--timecode \[\<string\>\]](#--timecode-string)
  - [--tcfile-in \<string\>](#--tcfile-in-string)
  - [--timebase \<int\>/\<int\>](#--timebase-intint)
  - [--input-hevc-bsf \<string\>](#--input-hevc-bsf-string)
  - [--adapt-resolution \<int\>x\<int\>](#--adapt-resolution-intxint)
  - [--input-pixel-format \<string\>](#--input-pixel-format-string)
  - [--offset-video-dts-advance](#--offset-video-dts-advance)
  - [--allow-other-negative-pts](#--allow-other-negative-pts)
- [vppオプション](#vppオプション)
  - [vppフィルタの適用順](#vppフィルタの適用順)
  - [--vpp-colorspace \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-colorspace-param1value1param2value2)
  - [--vpp-libplacebo-tonemapping \[\<param1\>=\<value1\>\]\[,\<param2\>=\<value2\>\],...](#--vpp-libplacebo-tonemapping-param1value1param2value2)
  - [--vpp-libplacebo-tonemapping-lut \<string\>](#--vpp-libplacebo-tonemapping-lut-string)
  - [--vpp-rff](#--vpp-rff)
  - [--vpp-delogo \<string\>\[,\<param1\>=\<value1\>\]\[,\<param2\>=\<value2\>\]...](#--vpp-delogo-stringparam1value1param2value2)
  - [--vpp-afs \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-afs-param1value1param2value2)
  - [--vpp-bwdif \[\<param1\>=\<value1\>\]](#--vpp-bwdif-param1value1)
  - [--vpp-yadif \[\<param1\>=\<value1\>\]](#--vpp-yadif-param1value1)
  - [--vpp-nnedi \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-nnedi-param1value1param2value2)
  - [--vpp-rtgmc \[\<param1\>=\<value1\>\]](#--vpp-rtgmc-param1value1)
  - [--vpp-rtgmc-bob \[\<param1\>=\<value1\>\]](#--vpp-rtgmc-bob-param1value1)
  - [--vpp-rtgmc-search-prefilter \[\<param1\>=\<value1\>\]](#--vpp-rtgmc-search-prefilter-param1value1)
  - [--vpp-rtgmc-edi \[\<param1\>=\<value1\>\]](#--vpp-rtgmc-edi-param1value1)
  - [--vpp-rtgmc-retouch \[\<param1\>=\<value1\>\]](#--vpp-rtgmc-retouch-param1value1)
  - [--vpp-rtgmc-shimmer-repair \[\<param1\>=\<value1\>\]](#--vpp-rtgmc-shimmer-repair-param1value1)
  - [--vpp-rtgmc-primitive \[\<param1\>=\<value1\>\]](#--vpp-rtgmc-primitive-param1value1)
  - [--vpp-degrain \[\<param1\>=\<value1\>\]](#--vpp-degrain-param1value1)
  - [--vpp-kfm \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-kfm-param1value1param2value2)
  - [--vpp-decomb \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-decomb-param1value1param2value2)
  - [--vpp-deinterlace \<string\>](#--vpp-deinterlace-string)
  - [--vpp-deint-csp \<string\>](#--vpp-deint-csp-string)
  - [--vpp-ivtc \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-ivtc-param1value1param2value2)
  - [--vpp-decimate \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-decimate-param1value1param2value2)
  - [--vpp-mpdecimate \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-mpdecimate-param1value1param2value2)
  - [--vpp-convolution3d \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-convolution3d-param1value1param2value2)
  - [--vpp-smooth \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-smooth-param1value1param2value2)
  - [--vpp-denoise-dct \[\<param1\>=\<value1\>\]\[,\<param2\>=\<value2\>\],...](#--vpp-denoise-dct-param1value1param2value2)
  - [--vpp-bm3d \[\<param1\>=\<value1\>\]\[,\<param2\>=\<value2\>\],...](#--vpp-bm3d-param1value1param2value2)
  - [--vpp-fft3d \[\<param1\>=\<value1\>\]\[,\<param2\>=\<value2\>\],...](#--vpp-fft3d-param1value1param2value2)
  - [--vpp-msmooth \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-msmooth-param1value1param2value2)
  - [--vpp-knn \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-knn-param1value1param2value2)
  - [--vpp-nlmeans \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-nlmeans-param1value1param2value2)
  - [--vpp-pmd \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-pmd-param1value1param2value2)
  - [--vpp-hqdn3d \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-hqdn3d-param1value1param2value2)
  - [--vpp-denoise \<int\> or \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-denoise-int-or-param1value1param2value2)
  - [--vpp-image-stab \<string\>](#--vpp-image-stab-string)
  - [--vpp-mctf \[ "auto" or \<int\> \]](#--vpp-mctf--auto-or-int-)
  - [--vpp-subburn \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-subburn-param1value1param2value2)
  - [--vpp-libplacebo-shader \[\<param1\>=\<value1\>\]\[,\<param2\>=\<value2\>\],...](#--vpp-libplacebo-shader-param1value1param2value2)
  - [--vpp-descale \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-descale-param1value1param2value2)
  - [--vpp-resize \<string\>](#--vpp-resize-string)
  - [--vpp-resize-mode \<string\>](#--vpp-resize-mode-string)
  - [--vpp-unsharp \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-unsharp-param1value1param2value2)
  - [--vpp-vinverse \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-vinverse-param1value1param2value2)
  - [--vpp-chromashift \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-chromashift-param1value1param2value2)
  - [--vpp-deblock \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-deblock-param1value1param2value2)
  - [--vpp-deflicker \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-deflicker-param1value1param2value2)
  - [--vpp-autolevels \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-autolevels-param1value1param2value2)
  - [--vpp-stab \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-stab-param1value1param2value2)
  - [--vpp-colorfix \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-colorfix-param1value1param2value2)
  - [--vpp-dehalo \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-dehalo-param1value1param2value2)
  - [--vpp-finedehalo \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-finedehalo-param1value1param2value2)
  - [--vpp-hqdering \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-hqdering-param1value1param2value2)
  - [--vpp-mosquitonr \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-mosquitonr-param1value1param2value2)
  - [--vpp-edgelevel \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-edgelevel-param1value1param2value2)
  - [--vpp-msharpen \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-msharpen-param1value1param2value2)
  - [--vpp-cas \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-cas-param1value1param2value2)
  - [--vpp-warpsharp \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-warpsharp-param1value1param2value2)
  - [--vpp-detailsharpen \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-detailsharpen-param1value1param2value2)
  - [--vpp-maa \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-maa-param1value1param2value2)
  - [--vpp-detail-enhance \<int\>](#--vpp-detail-enhance-int)
  - [--vpp-rotate \<int\>](#--vpp-rotate-int)
  - [--vpp-transform \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-transform-param1value1param2value2)
  - [--vpp-softlight \[\<param1\>=\<value1\>\]\[,\<param2\>=\<value2\>\],...](#--vpp-softlight-param1value1param2value2)
  - [--vpp-curves \[\<param1\>=\<value1\>\]\[,\<param2\>=\<value2\>\],...](#--vpp-curves-param1value1param2value2)
  - [--vpp-tweak \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-tweak-param1value1param2value2)
  - [--vpp-deband \[\<param1\>=\<value1\>\[,\<param2\>=\<value2\>\]...\]](#--vpp-deband-param1value1param2value2)
  - [--vpp-libplacebo-deband \[\<param1\>=\<value1\>\]\[,\<param2\>=\<value2\>\],...](#--vpp-libplacebo-deband-param1value1param2value2)
  - [--vpp-pad \<int\>,\<int\>,\<int\>,\<int\>](#--vpp-pad-intintintint)
  - [--vpp-overlay \[\<param1\>=\<value1\>\]\[,\<param2\>=\<value2\>\],...](#--vpp-overlay-param1value1param2value2)
  - [--vpp-perc-pre-enc](#--vpp-perc-pre-enc)
  - [--vpp-mfx-insert-clcopy \[\<int\>\]](#--vpp-mfx-insert-clcopy-int)
  - [--vpp-anime4k-shader \[\<param1\>=\<value1\>\]\[,\<param2\>=\<value2\>\],...](#--vpp-anime4k-shader-param1value1param2value2)
  - [--vpp-onnx \[\<param1\>=\<value1\>\]\[,\<param2\>=\<value2\>\],...](#--vpp-onnx-param1value1param2value2)
  - [--vpp-onnx-deint \[\<param1\>=\<value1\>\]\[,\<param2\>=\<value2\>\],...](#--vpp-onnx-deint-param1value1param2value2)
  - [--vpp-vhs-restore \[\<param1\>=\<value1\>\]\[,\<param2\>=\<value2\>\],...](#--vpp-vhs-restore-param1value1param2value2)
  - [--vpp-onnx-model-dir \<string\>](#--vpp-onnx-model-dir-string)
  - [--vpp-onnx-cache-dir \<string\>](#--vpp-onnx-cache-dir-string)
  - [--vpp-ai-frameinterp \[\<param1\>=\<value1\>\]\[,\<param2\>=\<value2\>\],...](#--vpp-ai-frameinterp-param1value1param2value2)
  - [--vpp-perf-monitor](#--vpp-perf-monitor)
- [制御系のオプション](#制御系のオプション)
  - [--parallel \[\<int\>\] or \[\<string\>\]](#--parallel-int-or-string)
  - [--parallel-force-large-memory-filters](#--parallel-force-large-memory-filters)
  - [-a, --async-depth \<int\>](#-a---async-depth-int)
  - [--input-buf \<int\>](#--input-buf-int)
  - [--output-buf \<int\>](#--output-buf-int)
  - [--mfx-thread \<int\>](#--mfx-thread-int)
  - [--gpu-copy](#--gpu-copy)
  - [--output-thread \<int\>](#--output-thread-int)
  - [--min-memory](#--min-memory)
  - [--(no-)timer-period-tuning](#--no-timer-period-tuning)
  - [--log \<string\>](#--log-string)
  - [--log-level \[\<param1\>=\]\<value\>\[,\<param2\>=\<value\>\]...](#--log-level-param1valueparam2value)
  - [--log-opt \<param1\>=\<value\>\[,\<param2\>=\<value\>\]...](#--log-opt-param1valueparam2value)
  - [--log-framelist \[\<string\>\]](#--log-framelist-string)
  - [--log-packets \[\<string\>\]](#--log-packets-string)
  - [--log-mux-ts \[\<string\>\]](#--log-mux-ts-string)
  - [--thread-affinity \[\<string1\>=\]{\<string2\>\[#\<int\>\[:\<int\>\]...\] or 0x\<hex\>}](#--thread-affinity-string1string2intint-or-0xhex)
  - [--thread-priority \[\<string1\>=\]\<string2\>\[#\<int\>\[:\<int\>\]...\]](#--thread-priority-string1string2intint)
  - [--thread-throttling \[\<string1\>=\]\<string2\>\[#\<int\>\[:\<int\>\]...\]](#--thread-throttling-string1string2intint)
  - [--option-file \<string\>](#--option-file-string)
  - [--benchmark \<string\>](#--benchmark-string)
  - [--bench-quality "all" or \<int\>\[,\<int\>\]...](#--bench-quality-all-or-intint)
  - [--max-procfps \<int\>](#--max-procfps-int)
  - [--avoid-idle-clock \<string\>\[=\<float\>\]](#--avoid-idle-clock-stringfloat)
  - [--lowlatency](#--lowlatency)
  - [--fallback-bitdepth](#--fallback-bitdepth)
  - [--avsdll \<string\>](#--avsdll-string)
  - [--vsdir \<string\> \[Windows専用\]](#--vsdir-string-windows専用)
  - [--vpy-assume-script-dir](#--vpy-assume-script-dir)
  - [--process-codepage \<string\>](#--process-codepage-string)
  - [--task-perf-monitor](#--task-perf-monitor)
  - [--opencl-task-threads \<auto|int\>](#--opencl-task-threads-autoint)
  - [--cl-perf-dump \<dir\>](#--cl-perf-dump-dir)
  - [--cl-perf-timeline \[\<float\>\]](#--cl-perf-timeline-float)
  - [--ocloc-path \<path\>](#--ocloc-path-path)
  - [--python \<string\>](#--python-string)
  - [--perf-monitor \[\<string\>\[,\<string\>\]...\]](#--perf-monitor-stringstring)
  - [--perf-monitor-interval \<int\>](#--perf-monitor-interval-int)

## コマンドラインの例


### 基本的なコマンドの表記
```Batchfile
QSVEncC.exe [Options] -i <filename> -o <filename>
```

### もっと実用的なコマンド
#### hwデコードを使用する例
```Batchfile
QSVEncC --avhw -i "<mp4(H.264/AVC) file>" -o "<outfilename.264>"
```

#### hwデコードを使用する例 (インタレ保持)
```Batchfile
QSVEncC --avhw --interlace tff -i "<mp4(H.264/AVC) file>" -o "<outfilename.264>"
```

#### avs(Avisynth)の例 (avsやvpyはvfw経由でも読み込み可能です)
```Batchfile
QSVEncC -i "<avsfile>" -o "<outfilename.264>"
```

#### パイプ利用の例
```Batchfile
avs2pipemod -y4mp "<avsfile>" | QSVEncC --y4m -i - -o "<outfilename.264>"
```

#### ffmpegからパイプ渡し

```Batchfile
ffmpeg -y -i "<ソース動画>" -an -pix_fmt yuv420p -f yuv4mpegpipe - | QSVEncC --y4m -i - -o "<outfilename.264>"
```

#### ffmpegから映像と音声を両方パイプ渡したい
--> "nut"フォーマットでくるんで受け渡しするとよいでしょう
```Batchfile
ffmpeg -y -i "<input>" <options for ffmpeg> -codec:a copy -codec:v rawvideo -pix_fmt yuv420p -f nut - | QSVEncC --avsw -i - --audio-codec aac -o "<outfilename.mp4>"
```

#### ffmpegにQSVEncCでのフィルタ処理の結果を渡したい
--> "nut"フォーマットでフレームと音声を渡すとよいでしょう。
```Batchfile
QSVEncC -i "<input>" <filter options> --audio-copy -c raw --output-format nut -o - | ffmpeg -y -f nut -i - <encode options for ffmpeg> -o output.mp4
```

#### 可能な限り入力ファイルから音声・字幕・metadataなどをコピーする

```Batchfile
QSVEncC -i "<input>" <encode options> --colormatrix auto --transfer auto --colorprim auto --chromaloc auto --max-cll copy --master-display copy --dhdr10-info copy --dolby-vision-rpu copy --video-metadata copy --audio-copy --audio-metadata copy  --sub-copy --sub-metadata copy --data-copy --attachment-copy --chapter-copy -o output.mkv
```

#### raw H.264/ESのmux
H.264/ESで出力し、mp4に格納したり、AAC音声とmuxする場合には、L-SMASHを使って、

```Batchfile
muxer.exe -i "<raw H.264/ES file>" -i "<ADTS-AAC>" -o "<muxed mp4 file>"
```

としてAAC音声と多重化できます。音声がALACの場合には、

```Batchfile
muxer.exe -i "<raw H.264/ES file>" -o "<video mp4file>"
remuxer.exe -i "<video mp4file>" -i "<m4a(ALAC in mp4)file>" -o "<muxed mp4 file>"
```

のように2段階のステップが必要です。

同様にmkvtoolnixに含まれるmkvmergeでmuxし、mkvに格納することもできます。


## オプションの指定方法

```
-<短縮オプション名>、--<オプション名> <引数>  
引数なしの場合は単体で効果を発揮。

引数のタイプは
- なし
- <int>　　 整数で指定
- <float>　小数点で指定
- <string> 文字列で指定

引数の [ ] { } 内は、省略可能です。
"..." は繰り返し意味します。

--(no-)xxx
と付いている場合は、--no-xxxとすることで、--xxxと逆の効果を得る。  
例1: --xxx : xxxを有効にする → --no-xxx: xxxを無効にする  
例2: --xxx : xxxを無効にする → --no-xxx: xxxを有効にする
```

## 表示系オプション

### -h,-? --help
ヘルプの表示

### -v, --version
バージョンの表示

### --option-list
オプションリストの表示。

### --check-hw
ハードウェアエンコの可否の表示。

### --check-lib
インストールされているMedia SDKのAPIバージョンの表示。

### --check-impl
インストールされているVPLのAPIバージョンの表示。

### --check-features
QSVEncの使用可能なエンコード機能を表示する。

### --check-features-html [&lt;string&gt;]
QSVEncの使用可能なエンコード機能情報を指定したファイルにhtmlで出力する。
特に指定がない場合は、"qsv_check.html"に出力する。

### --check-environment
QSVEncCの認識している環境情報を表示

### --check-device
QSVを利用可能なデバイスを表示

### --check-clinfo
OpenCLの情報を表示

### --check-codecs, --check-decoders, --check-encoders
利用可能な音声コーデック名を表示

### --check-profiles &lt;string&gt;
指定したコーデックの利用可能な音声プロファイル名を表示

### --check-formats
利用可能な出力フォーマットを表示

### --check-protocols
利用可能なプロトコルを表示

### --check-avdevices
利用可能なデバイス(libavdeviceのデバイス)を表示

### --check-filters
利用可能な音声フィルタを表示

### --check-avversion
dllのバージョンを表示

## エンコードの基本的なオプション

### --backend &lt;auto|qsv|vaapi&gt;
Linux 版のバックエンドを指定する。既定値は `auto`。VA-API を無効にしてビルドした場合、このオプションは使用できない。

- `auto`: oneVPL による QSV のデバイスを列挙し、0 台なら WARN を表示して VA-API に切り替える。`QSVENC_VPL_DISABLE=1` のときは QSV の列挙を省略し、直接 VA-API を使用する。QSV を選択した後のエンコードエラーでは切り替えない。
- `qsv`: oneVPL による QSV を使用する。
- `vaapi`: Intel GPU の VA-API を使用する。oneVPL / Media SDK のランタイムは不要。

`auto` では最初にドライバの配置を確認する。`iHD_drv_video.so` が見つからない場合は、別プロセスで QSV の初期化を検査する。有効な機能情報キャッシュに `Backend qsv` の記録があり、保存した探索パス・関連ライブラリの更新情報などが一致すれば、この検査を省略する。VA-API の記録だけでは検査を省略しない。

`--check-hw` / `--check-features` / `--check-device` と組み合わせると、指定したバックエンドのデバイス情報を表示する。`--backend vaapi --check-features` で、ドライバが対応するコーデック、ビット深度、RC、EncSlice / LP、qualityLevels を確認できる。

VA-API の `-d` は、VPL で使用できる GPU に QSV と同じ番号を割り当て、それ以外の GPU は後ろの番号にする。`--backend vaapi --check-device` で番号を確認できる。VPL が使用できない場合、`QSVENC_VPL_DISABLE=1` の場合、または `LIBVA_DRIVER_NAME` に `iHD` 以外を指定した場合（大文字小文字は無視）は、Intel の render node 順になる。`iHD` 以外の指定時は VPL を使用せず、`auto` は直接 VA-API を選択する。明示した `--backend qsv` は従来どおり QSV を試行する。

VA-API では raw / `--avsw` 入力を使い、入力の自動選択もソフトウェアデコードになる。`--avhw` を指定した場合は警告を表示して `--avsw` に変更する。明示的な VA-API 選択と `auto` からの切り替えの両方に適用する。H.264 / HEVC / VP9 / AV1、8 / 10bit の YUV 4:2:0、CQP / CBR / VBR / ICQ / QVBR / AVBR は、GPU とドライバの対応範囲で使用できる。ICQ 非対応時は WARN を表示して CQP に切り替える。OpenCL が使用できれば、`--crop` / `--output-res`、`--vpp-resize` / `--vpp-colorspace` などの OpenCL フィルタも使用できる。フィルタなしのエンコードには OpenCL は不要だが、無効時に OpenCL フィルタを指定するとエラーになる。HEVC の HDR10 / HDR10+ / Dolby Vision メタデータにも対応する。

VA-API では MFX VPP (`--vpp-mfx-*`、MFX のインターレース解除・ノイズ除去・AI 処理など)、LA / LA-ICQ / LA-HRD / VCM、`--dynamic-rc`、`--parallel`、`--ssim` / `--psnr` / `--vmaf` は使用できない。インターレースを保持したエンコードはエラーになる (OpenCL でのインターレース解除は使用可能)。avsw 入力 (自動選択を含む) の解像度変更は OpenCL で起動時の出力解像度へリサイズする。初期解像度を超えて拡大する入力には `--adapt-resolution` で最大寸法を指定する。OpenCL がない場合の解像度変更はエラーになる。`--b-pyramid` など、対応していないエンコードオプションを既定値から変更すると WARN を表示して無視する。

### -d, --device &lt;string&gt; or &lt;int&gt;
使用するデバイス番号の指定 (auto(デフォルト), 1, 2, 3, ...)

### -c, --codec &lt;string&gt;
エンコードするコーデックの指定
 - h264 (デフォルト)
 - hevc
 - mpeg2
 - vp9
 - av1
 - raw
 - av_xxx (avcodecエンコーダを使用)

avcodecエンコーダ（av_xxx形式）を使用する場合、```--check-encoders```オプションで利用可能なエンコーダを確認できます。またエンコーダのパラメータは [--avcodec-prms](#--avcodec-prms-string)でのみ指定できます。(通常のパラメータは無視されます)

   ```-c raw```の場合は、エンコードをせず、rawフレームを出力します。

### -o, --output &lt;string&gt;
出力ファイル名の表示、"-"でパイプ出力

### -i, --input &lt;string&gt;
入力ファイル名の設定、"-"でパイプ入力

QSVEncの入力方法は下の表のとおり。入力フォーマットをしてしない場合は、拡張子で自動的に判定される。

| 使用される読み込み |  対象拡張子 |
|:---|:---|          
| Avisynthリーダー    | avs |
| VapourSynthリーダー | vpy |
| aviリーダー         | avi |
| y4mリーダー         | y4m |
| rawリーダー         | yuv |
| avhw/avswリーダー | それ以外 |

| 入力方法の対応色空間 | yuv420 | yuy2 | yuv422(*) | yuv444 | rgb24 | rgb32 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| raw               |   ◎   |      |   ◎   |   ◎   |        |       |
| y4m               |   ◎   |      |   ◎   |   ◎   |        |       |
| avi               |   ○   |  ○  |        |        |   ○   |   ○  |
| avs               |   ◎   |  ○  |   ◎   |   ◎   |        |       |
| vpy               |   ◎   |      |   ◎   |   ◎   |        |       |
| avhw              |   ◎   |      |        |       |        |       |
| avsw              |   ◎   |      |   ◎   |   ◎   |   ○   |   ○   |

(*) yuv422はLinuxでは非対応となります。  
◎ … 8bit / 9bit / 10bit / 12bit / 14bit / 16bitに対応  
○ … 8bitのみ対応  
無印 ... 非対応

### --raw
入力をraw形式に設定する。
入力解像度、入力fpsの設定が必要。

### --y4m
入力をy4m(YUV4MPEG2)形式として読み込む。

### --avi
入力ファイルをaviファイルとして読み込む。

### --avs
入力ファイルをAvisynthで読み込む。

QSVEncCはデフォルトではUTF-8モードで動作するため、AvisynthスクリプトはUTF-8(BOM無し)とする必要がある。
一般的なShiftJISがデフォルトの文字コードとなっている環境で、従来のShiftJISのスクリプトを使用する場合には、
"[--process-codepage](#--process-codepage-string) os" オプションを追加して、モードを切り替えてください。

### --vpy
### --vpy-mt
入力ファイルをVapourSynthで読み込む。vpy-mtはマルチスレッド版。

### --avsw [&lt;string&gt;]
avformat + sw decoderを使用して読み込む。ffmpegの対応するほとんどのコーデックを読み込み可能。

追加のパラメータで使用するデコーダ名を指定可能。特に指定のない場合、デコーダは自動的に選択される。

### --avhw
avformat + QSV decoderを使用して読み込む。
デコードからエンコードまでを一貫してGPUで行うため高速。

| コーデック | 対応状況 |
|:---|:---:|
| MPEG1      | ○ |
| MPEG2      | ○ |
| H.264/AVC  | ○ |
| H.265/HEVC | ○ |
| VP8        | × |
| VP9        | ○ |
| AV1        | ○ |
| VC-1       | × |
| WMV3/WMV9  | × |

### --interlace &lt;string&gt;
**入力**フレームがインターレースかどうかと、そのフィールドオーダーを設定する。

- **パラメータ**
  - none ... プログレッシブ
  - tff ... トップフィールドファースト
  - bff ... ボトムフィールドファースト
  - auto ... 自動検出

### --crop &lt;int&gt;,&lt;int&gt;,&lt;int&gt;,&lt;int&gt;
左、上、右、下の切り落とし画素数。

### --frames &lt;int&gt;
読み込むフレーム数。 (注: 入力ベースである点に注意、出力ベースではない)

### --fps &lt;int&gt;/&lt;int&gt; or &lt;float&gt;
--rawを使用した時の入力フレームレートの設定。--raw以外での使用は非推奨。

raw形式の場合のみ有効で、その他の場合は無視されるか、fps推定のヒントとしてのみ扱われる。

### --input-res &lt;int&gt;x&lt;int&gt;
入力解像度の設定。raw形式の場合は必須。

### --output-res &lt;int&gt;x&lt;int&gt;[,&lt;string&gt;=&lt;string&gt;]
出力解像度の設定。入力解像度と異なる場合、自動的にHW/GPUリサイズを行う。

指定がない場合、入力解像度と同じになり、リサイズは行われない。

- **特殊な値について**
  - 0 ... 入力解像度と同じ
  - 縦横のどちらかを負の値  
    アスペクト比を維持したまま、片方に合わせてリサイズ。ただし、その負の値で割り切れる数にする。

- **パラメータ**
  - preserve_aspect_ratio=&lt;string&gt;  
    指定解像度(指定枠)の縦横どちらかに合うよう、入力アスペクト比を維持しながらリサイズする。
    - increase ... 拡大してアスペクト比を維持する (指定枠に外接するよう調整)
    - decrease ... 縮小してアスペクト比を維持する (指定枠に収めるように調整)
  - ignore_sar=&lt;bool&gt;  
    負の値で自動リサイズする際、入出力のSAR比を無視して計算する。デフォルトでは無効(false)。

- 使用例
  ```
  例: 入力が1280x720の場合
  --output-res 1024x576 -> 通常の指定方法
  --output-res 960x0    -> 960x720にリサイズ (0のほうは720のまま)
  --output-res 1920x-2  -> 1920x1080にリサイズ (アスペクト比が維持できるように調整)

  --output-res 1440x1440,preserve_aspect_ratio=increase -> 2560x1440にリサイズ
  --output-res 1440x1440,preserve_aspect_ratio=decrease -> 1440x810にリサイズ
  ```

### --input-csp &lt;string&gt;
raw読み込み時の入力色空間の設定。デフォルトはyv12。
```
  yv12, nv12, p010, yuv420p9le, yuv420p10le, yuv420p12le, yuv420p14le, yuv420p16le
  yuv422p, yuv422p9le, yuv422p10le, yuv422p12le, yuv422p14le, yuv422p16le
  yuv444p, yuv444p9le, yuv444p10le, yuv444p12le, yuv444p14le, yuv444p16le
```

### --output-csp &lt;string&gt;
出力色空間の設定。デフォルトは yuv420。
```
yuv420, yuv422, yuv444, rgb
```

### --output-depth &lt;int&gt;
出力ビット深度の設定。 デフォルトは 8。
```
8, 10
```

## エンコードモードのオプション

デフォルトはICQ(固定品質モード)。

### --icq &lt;int&gt; (ICQ, 固定品質モード: デフォルト 23)
### --la-icq &lt;int&gt; (LA-ICQ, 先行探索付き固定品質モード: デフォルト 23)
固定品質系のモード。設定値は低い値ほど高品質になる。

### --cqp &lt;int&gt; or &lt;int&gt;:&lt;int&gt;:&lt;int&gt;　(CQP, 固定量子化量)
CQP(固定量子化量)でエンコードを行う。&lt;Iフレーム&gt;:&lt;Pフレーム&gt;:&lt;Bフレーム&gt;のQP値を設定。
設定値は低い値ほど高品質になる。
基本的にQP値は I &lt; P &lt; B になるように設定することをおすすめ。

### --cbr &lt;int&gt;  (CBR, 固定ビットレート)
### --vbr &lt;int&gt;  (VBR, 可変ビットレート)
### --avbr &lt;int&gt; (AVBR, 適応的可変ビットレート)
### --la &lt;int&gt;   (LA, 先行探索レート制御, lookahead)
### --la-hrd &lt;int&gt; (LA-HRD, 先行探索レート制御 (HRD互換), lookahead)
### --vcm &lt;int&gt; (VCM, ビデオ会議モード)
ビットレートをkbps単位で指定してエンコードを行う。
AVBRはAPI v1.3以降で、より柔軟なビットレート配分が行える。
Lookaheadは更に多くのフレームをあらかじめ解析し、より最適なビットレート配分を行う。

### --qvbr &lt;int&gt;, --qvbr-q &lt;int&gt; (QVBR, 品質ベース可変ビットレート)
### --qvbr-qualityで指定した品質(デフォルト 23)をベースに、--qvbrで指定したビットレートでエンコードを行う。
設定値は低い値ほど高品質になる。

### --fallback-rc
使用できないレート制御モードが指定された場合に、エラー終了するのではなく、自動的により一般的にサポートされるレート制御モードにフォールバックする。ビットレート指定系なら最終的にVBRを、品質指定系なら最終的にCQPを使用する。

### --workaround-hevc10bit-enctools / --no-workaround-hevc10bit-enctools

AlderLake以前のiGPUで10bit HEVC FFエンコード時にEncTools関連オプション(--scenario-info, --extbrc, --tune)を使用すると画像が破綻することがある問題の回避策。

有効にすると、該当するGPU世代で上記オプションを警告付きで自動的に無効化する。デフォルトでは有効。

**エンコードモードの選択について**
CBR/VBR/AVBRなどのモードは高速なかわりに画質が悪い傾向があり、容量を喰うところで映像が破綻しやすい。
画質を維持しながらエンコードするには、なるべく固定品質系や先行探索レート制御系のオプション(ICQ, LA-ICQ, QVBR, LA等)を使用したほうが良いと思う。
ある程度容量が膨れてもよい場合には、低めのQP値に指定したCQPモードが高速でよいかもしれない。

ただし、特定機器用エンコード、例えばBD用エンコードのような、
上限ビットレートを気にする場合があるときには、最大ビットレートを指定可能なVBR/CBRモードを使用する必要がある。


## フレームバッファのオプション

**フレームバッファの種類**  

| OS  | システムメモリ | ビデオメモリ |
|:---|:---:|:---:|
| Windows | system | d3d9 / d3d11 |
| Linux   | system | va           |

フレームバッファの種類の決定は、デフォルトでは下記のように自動で行われる。

**Windows**  
<u>QSVエンコード使用時:</u>  
特に指定のない場合、dGPUありでも利用可能なd3d11を使用する。

<u>QSVエンコードを使用しない場合 (デコードのみの場合):</u>  
ビデオメモリはQSVでの処理は高速だが、そのフレームをCPU側に転送するのが非常に遅い。このため、エンコードをせず、デコードやVPPの結果を他のアプリケーションに渡す場合、systemメモリを使用する。

**Linux**  
安定性確保のため、systemメモリを使用する。


### --disable-d3d (Win)
### --disable-va (Linux)
ハードウェアエンコ時にバッファとしてビデオメモリでなく、CPU側のメモリを使用する。このモードではOpenCLフィルタを使用できない点に注意。

### --d3d
d3d9 または d3d11 ビデオメモリを使用する。 (Windows)

### --d3d9
d3d9ビデオメモリを使用する。 (Windows)

### --d3d11
d3d11ビデオメモリを使用する。 (Windows)

### --va
vaビデオメモリを使用する。(Linux)


## その他のオプション

### --function-mode &lt;string&gt;
QSVの動作モードを選択。

- **パラメータ**
  - auto (default)  
    適切なものを自動的に選択。

  - PG  
    部分的にGPU EUを使用したエンコードを行う。

  - FF  
    エンコードの全工程で固定回路(Fixed Func)を使用し、完全HWエンコを行う。
    GPUに負荷をかけることなく、低電力でエンコード可能。使用可能な機能がPGと異なる場合がある。


### --fixed-func
```--function-mode FF```に同じ。

### --hyper-mode &lt;string&gt;
Intel Deep Linkを活用し、Intelの内蔵GPU(iGPU)と外部GPU(dGPU)を使用したエンコードの高速化(Hyper Encode)を使用する。

エンコード設定が両方のGPUで共通で使用できるものとする必要があり、この制約により一部のオプションが自動的に無効になることがある点に注意。

- **パラメータ**
  - off (default)  

  - on  
    オプション調整等を行い、可能な限りHyper Encodeを使用します。

  - adaptive  
    オプション調整等はせず、可能な場合にHyper Encodeを使用します。

### --max-bitrate &lt;int&gt;
最大ビットレート(kbps単位)。

### --vbv-bufsize &lt;int&gt;
VBVバッファサイズ (kb単位).

### --qvbr-quality &lt;int&gt;
--qvbr使用時の品質の指定。--qvbrと併せて使用する。 (0 - 51, default = 23)

### --avbr-unitsize &lt;int&gt;
AVBRモード時のビットレート配分単位を、100フレーム単位で指定する。デフォルトは90(=9000フレーム)。Intel Media SDKにもあまり説明がなく、正直よくわからない。

### --qp-min &lt;int&gt; or &lt;int&gt;:&lt;int&gt;:&lt;int&gt;
最小QP値を&lt;Iフレーム&gt;:&lt;Pフレーム&gt;:&lt;Bフレーム&gt;で設定する。
ビットレート指定のエンコードモード使用時のみ有効。設定したQP値より低いQP値は使用されなくなる。

ビットレート指定モードなどで、静止画などの部分で過剰にビットレートが割り当てられることがあるのを抑制したりするのに使用する。

### --qp-max &lt;int&gt; or &lt;int&gt;:&lt;int&gt;:&lt;int&gt;
最大QP値を&lt;Iフレーム&gt;:&lt;Pフレーム&gt;:&lt;Bフレーム&gt;設定する。
ビットレート指定のエンコードモード使用時のみ有効。設定したQP値より高いQP値は使用されなくなる。

指定したビットレートを超えてでも、動画のどんな部分でもある程度の品質を維持したい場合に使用する。

### --qp-offset &lt;int&gt;[:&lt;int&gt;][:&lt;int&gt;]...
ピラミッド参照の階層ごとに使用するQPのオフセットを指定する。(デフォルト = 0)

例:ピラミッド参照の第1層目のQPを+1、 第2層目を+2。
```
--qp-offset 1:2
```

### -u, --quality &lt;string&gt;
エンコード品質と速度のバランスの設定。速度重視か画質重視かを決める。数字でもOKで、bestが1で、fastestが7。
```
best, higher, high, balanced(default), fast, faster, fastest
```

### --dynamic-rc &lt;int&gt;:&lt;int&gt;:&lt;int&gt;&lt;int&gt;,&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;],...  
指定した入力フレーム番号または表示時刻の範囲について、レート制御のパラメータを変更する。指定可能なパラメータは各レート制御モードと、最大ビットレート、目標品質(qvbr-quality)。

- **範囲パラメータ**
  - `start=<int>`, `end=<int>`: 入力フレーム番号で指定する。`start <= フレーム番号 <= end` の両端を含む範囲。`start` は必須で、`end` の省略時は終端まで。
  - `start-time=<float>`, `end-time=<float>`: 秒単位の表示時刻で指定する。`start-time <= 表示時刻 < end-time` の終了を含まない範囲。省略した側はストリームの先頭または終端になる。

  フレーム番号と表示時刻の範囲パラメータは、同じ `--dynamic-rc` 内では併用できない。複数の `--dynamic-rc` 間では混在できる。

- **必須パラメータ**
  下記パラメータのうち、必ずひとつは指定が必要。
  - [icq](./QSVEncC_Options.ja.md#--icq-int-icq-intelligent-const-quality-mode-default-23)=&lt;int&gt;  
  - [la-icq](./QSVEncC_Options.ja.md#--la-icq-int-la-icq-lookahead-based-icq-mode-default-23)=&lt;int&gt;  
  - [cqp](./QSVEncC_Options.ja.md#--cqp-int-or-intintint)=&lt;int&gt; or cqp=&lt;int&gt;:&lt;int&gt;:&lt;int&gt;  
  - [cbr](./QSVEncC_Options.ja.md#--cbr-int--cbr-constant-bitrate-mode)=&lt;int&gt;  
  - [vbr](./QSVEncC_Options.ja.md#--vbr-int--vbr-variable-bitrate-mode)=&lt;int&gt;  
  - [avbr](./QSVEncC_Options.ja.md#--avbr-int-avbr-adaptive-variable-bitrate-mode)=&lt;int&gt;  
  - [la](./QSVEncC_Options.ja.md#--la-int---la-lookahead-mode)=&lt;int&gt;  
  - [la-hrd](./QSVEncC_Options.ja.md#--la-hrd-int-la-hrd-hrd-compliant-lookahead-mode)=&lt;int&gt;  
  - [vcm](./QSVEncC_Options.ja.md#--vcm-int-vcm-video-conference-mode)=&lt;int&gt;  
  - [qvbr](./QSVEncC_Options.ja.md#--qvbr-int---qvbr-q-int-qvbr-quality-based-vbr-mode)=&lt;int&gt;  

- **追加パラメータ**
  - [max-bitrate](./QSVEncC_Options.ja.md#--max-bitrate-int)=&lt;int&gt;  
  - [qvbr-quality](./QSVEncC_Options.ja.md#--qvbr-quality-int)=&lt;int&gt;  

- Examples
  ```
  例1: 入力フレーム番号 3000-3999 の間はvbrの12000kbpsでエンコード、
       入力フレーム番号 5000-5999 の間は固定品質の29.0でエンコードし、
       その他の領域は固定品質の25.0でエンコードする。
    --icq=25 --dynamic-rc 3000:3999,vbr=12000 --dynamic-rc 5000:5999,icq=29

  例2: 入力フレーム番号 3000までは、vbrの6000kbpsでエンコードし、
       入力フレーム番号 3000以降はvbrの12000kbpsでエンコードする。
    --vbr 6000 --dynamic-rc start=3000,vbr=12000

  例3: 表示時刻120.5秒以上210.0秒未満をvbrの3000kbpsでエンコードする。
    --dynamic-rc start-time=120.5,end-time=210.0,vbr=3000
  ```

### --la-depth &lt;int&gt;
あらかじめ分析するフレームの枚数を指定する。(10-100)  
インタレ保持の場合には、上限は半分の50となる。

AV1でlookaheadを使用したい場合は、従来の`--la` / `--la-icq` / `--la-hrd`レート制御モードではなく、EncToolsのLookAheadDepthとして`--la-depth`を`--vbr` / `--cbr`に重ねて使用する。`--icq`では`--la-depth`は使われず、警告のうえ 0 に戻される。IntelのFFmpeg QSV向け例ではExtBRCと組み合わせて有効化しているため、`--extbrc`と併用する。例:

```
--codec av1 --vbr 4000 --la-depth 40 --extbrc --i-adapt --b-adapt
```

### --la-window-size &lt;int&gt; 0(自動)
先行探索レート制御使用時の、上限ビットレートの計算幅をフレームの枚数で指定する。--max-bitrateと組み合わせて使用する。

### --la-quality &lt;string&gt;
先行探索の品質を設定する。slowになるほど遅くなるが品質が向上する。
mediumやfastでは、先行探索を縮小されたフレームで行い、高速に処理する。
- auto (default)
- fast ... x1/4の解像度で高速な分析を行う。
- medium ... x1/2の解像度で分析を行う。
- slow　... 等倍のフレームで高品質な分析を行う。

### --tune &lt;string&gt;[,&lt;string&gt;]...
エンコード品質をチューニングする。

- **parameters**
  - default
  - psnr
  - ssim
  - ms_ssim
  - vmaf
  - perceptual

### --scenario-info &lt;string&gt;
エンコード対象のシーンを指定し、各シーンに合わせたビットレートの最適化を行う。

- unknown (default)
- display_remoting
- video_conference
- archive
- live_streaming
- camera_capture
- video_surveillance
- game_streaming
- remote_gaming

### --extbrc
ExtBRCを有効にする。--adapt-ltrに必要。

### --mbbrc
マクロブロック単位でのレート制御を有効にする。デフォルトでは"-u"オプションに従い自動的にオン/オフが切り替わる。

### --i-adapt
適応的なIフレーム挿入を有効化する。

### --b-adapt
適応的なBフレーム挿入を有効化する。

### --strict-gop
固定GOP長を強制する。

### --gop-len &lt;int&gt;
最大GOP長。

### --open-gop
オープン GOPを使用する。

### -b, --bframes &lt;int&gt; [H.264/HEVC/MPEG2]
連続Bフレーム数。

oneVPLでは、GopRefDist - 1 に相当する。

### --gop-ref-dist &lt;int&gt;
GopRefDistパラメータを設定する。1 より大きい値で指定する。

oneVPLでは、H.264/HEVC/MPEGエンコードにおいて Bフレーム数+1 に相当する。

### --ref &lt;int&gt;
参照距離を設定する。QSVEncではあまり増やしても品質は向上しない。

### --b-pyramid
Bフレームピラミッド参照を有効にする。

### --weightb
重み付きBフレームを使用する。

### --weightp
重み付きPフレームを使用する。

### --direct-bias-adjust
B frame Direct/Skipの使用を最適化する。

### --adapt-ref
適応的に最適な参照フレームを選択し、エンコード品質の向上を図る。

### --adapt-ltr
Adaptive LTRを有効にする。

### --adapt-cqm
各フレームごとに適応的に量子化テーブルを選択し、主に特定条件下で主観品質の向上を図る。

### --mv-scaling &lt;string&gt;
動きベクトルのコストの調整。
- 0 ... 動きベクトルのコストを0として見積もる
- 1 ... 動きベクトルのコストをx1/2として見積もる
- 2 ... 動きベクトルのコストをx1/4として見積もる
- 3 ... 動きベクトルのコストをx1/8として見積もる

### --fade-detect
フェード検出を有効にする。

### --slices &lt;int&gt;
スライス数。指定なし、あるいは0で自動。

### --level &lt;string&gt;
エンコードするコーデックのLevelを指定する。指定しない場合は自動的に決定される。
```
h264:  auto, 1, 1b, 1.1, 1.2, 1.3, 2, 2.1, 2.2, 3, 3.1, 3.2, 4, 4.1, 4.2, 5, 5.1, 5.2, 6, 6.1, 6.2
hevc:  auto, 1, 2, 2.1, 3, 3.1, 4, 4.1, 5, 5.1, 5.2, 6, 6.1, 6.2
mpeg2: auto, low, main, high, high1440
av1:   auto, 2, 2.1, 2.2, 2.3, 3, 3.1, 3.2, 3.3, 4, 4.1, 4.2, 4.3, 5, 5.1, 5.2, 5.3, 6, 6.1, 6.2, 6.3, 7, 7.1, 7.2, 7.3
```

### --profile &lt;string&gt;
エンコードするコーデックのプロファイルを指定する。指定しない場合は自動的に決定される。
```
h264:  auto, baseline, main, high
hevc:  auto, main, main10
mpeg2: auto, Simple, Main, High
vp9:   0, 1, 2, 3
av1:   auto, main, high, pro
```

### --tier &lt;string&gt;
コーデックのtierを指定する。
```
hevc:  main, high
```

### --sar &lt;int&gt;:&lt;int&gt;
SAR比 (画素アスペクト比) の指定。

### --dar &lt;int&gt;:&lt;int&gt;
DAR比 (画面アスペクト比) の指定。

### --colorrange &lt;string&gt;
"auto"を指定することで、入力ファイルの値をそのまま反映できます。([avhw](#--avhw)/[avsw](#--avsw)読み込みのみ)
```
  limited, full, auto
```

### --videoformat &lt;string&gt;
```
  undef, ntsc, component, pal, secam, mac
```
### --colormatrix &lt;string&gt;
"auto"を指定することで、入力ファイルの値をそのまま反映できます。([avhw](#--avhw)/[avsw](#--avsw)読み込みのみ)
```
  undef, auto, bt709, smpte170m, bt470bg, smpte240m, YCgCo, fcc, GBR, bt2020nc, bt2020c
```
### --colorprim &lt;string&gt;
"auto"を指定することで、入力ファイルの値をそのまま反映できます。([avhw](#--avhw)/[avsw](#--avsw)読み込みのみ)
```
  undef, auto, bt709, smpte170m, bt470m, bt470bg, smpte240m, film, bt2020
```
### --transfer &lt;string&gt;
"auto"を指定することで、入力ファイルの値をそのまま反映できます。([avhw](#--avhw)/[avsw](#--avsw)読み込みのみ)
```
  undef, auto, bt709, smpte170m, bt470m, bt470bg, smpte240m, linear,
  log100, log316, iec61966-2-4, bt1361e, iec61966-2-1,
  bt2020-10, bt2020-12, smpte2084, smpte428, arib-std-b67
```  

### --chromaloc &lt;int&gt; or "auto"
出力データのchroma location flagを 0 ～ 5 の範囲で指定する。  
デフォルト = 0 (unspecified)

### --max-cll &lt;int&gt;,&lt;int&gt; or "copy" [HEVC, AV1]
MaxCLL and MaxFall を nits で指定する。"copy"とすると入力ファイルの値を出力ファイルにそのまま設定します。([avhw](#--avhw)/[avsw](#--avsw)読み込みのみ)  

[--repeat-headers](#--repeat-headers)が自動的に有効になる点に注意してください。  
```
例1: --max-cll 1000,300
例2: --max-cll copy  # 入力ファイルから値をコピー
```

### --master-display &lt;string&gt; or "copy" [HEVC, AV1]
Mastering display data の設定。"copy"とすると入力ファイルの値を出力ファイルにそのまま設定します。([avhw](#--avhw)/[avsw](#--avsw)読み込みのみ)  

[--repeat-headers](#--repeat-headers)が自動的に有効になる点に注意してください。  
```
例1: --master-display G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1)
例2: --master-display copy  # 入力ファイルから値をコピー
```

### --atc-sei &lt;string&gt; or &lt;int&gt; [HEVCのみ]
Alternative transfer characteristics SEI の設定。下記文字列または整数で指定する。
```
  undef, auto, bt709, smpte170m, bt470m, bt470bg, smpte240m, linear,
  log100, log316, iec61966-2-4, bt1361e, iec61966-2-1,
  bt2020-10, bt2020-12, smpte2084, smpte428, arib-std-b67
```  

### --dhdr10-info &lt;string&gt; [HEVC, AV1]
指定したjsonファイルから、HDR10+のメタデータを読み込んで反映する。実行には追加で[hdr10plus_gen.exe](https://github.com/rigaya/hdr10plus_gen)が必要。

### --dhdr10-info copy [HEVC, AV1]
HDR10+のメタデータを入力ファイルからそのままコピーします。
avhw読み込みでは、フレームの並び替えにタイムスタンプを使用するため、タイムスタンプの取得できないraw ESのような入力ファイルでは使用できません。
こうした場合には、avsw読み込みを使用してください。 

### --dhdr10-gen [HEVC, AV1]
最終出力の10bit PQ BT.2020 4:2:0フレームごとにHDR10+ Profile Aメタデータを生成し、同じエンコードで付与します。OpenCLが必要です。遅延は1フレームで、JSONファイルやシーン解析は不要です。`--dhdr10-info`とは併用できません。


### --dolby-vision-profile &lt;string&gt; [HEVC, AV1]
指定されたdolby visionプロファイルを適用します。[--dolby-vision-rpu](#--dolby-vision-rpu-string)との併用が推奨です。

HEVCのDolby Vision出力では、Dolby Vision用のVUI設定に加え、AUD / pic timing / buffering period のシグナリングが自動的に有効になります。repeat headers もDolby Vision出力時に自動的に挿入されます。

"copy" は、入力ファイルのdolby visionプロファイルを適用します。 ([avhw](#--avhw)/[avsw](#--avsw)読み込みのみ)

```
unset, copy, 5.0, 8.1, 8.2, 8.4, 10.0, 10.1, 10.2, 10.4
```

### --dolby-vision-rpu &lt;string&gt; [HEVC, AV1]
指定のrpuファイルに含まれるdolby visionのmetadataを出力ファイルに挿入します。[--dolby-vision-profile](#--dolby-vision-profile-string)との併用が推奨です。

現在のDolby Vision出力は BL+RPU のみです。BL+EL の出力には対応していません。

Dolby Visionのprofile/level bitrateおよびHRD制約をよりよく満たすには、bitrate/VBV制御可能なモードを使用し、[--max-bitrate](#--max-bitrate-int) / [--vbv-bufsize](#--vbv-bufsize-int) を適切に指定してください。`--cqp` / `--icq` のような品質ベースのモードも使用できますが、これらの制約をそれ自体で保証するものではありません。

### --dolby-vision-rpu copy [HEVC, AV1]
HEVCの入力ファイルから読み取ったdolby visionのmetadataを出力ファイルに挿入します。 [--dolby-vision-profile](#--dolby-vision-profile-string)との併用が推奨です。

avhw読み込みでは、フレームの並び替えにタイムスタンプを使用するため、タイムスタンプの取得できないraw ESのような入力ファイルでは使用できません。
こうした場合には、avsw読み込みを使用してください。 

### --dolby-vision-rpu-prm &lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...  

```--dolby-vision-rpu```用のパラメータを指定する。

- **パラメータ**
  
  - crop=&lt;bool&gt;  
    RPUのactive area offsetsを0に設定する (レターボックスなしの意味)。

- 使用例
  ```
  例:  --dolby-vision-rpu-prm crop=true
  ```


### --aud
Access Unit Delimiter NALを挿入する。

### --pic-struct
picture timing SEIを挿入する。

### --buf-period
buffering period SEIを挿入する。

### --repeat-headers
ヘッダを定期的に挿入する。

### --no-repeat-headers
ヘッダの定期的な挿入を無効化する。ただし、他のPPSの定期的な挿入を必要とするオプションを使用した場合、本オプションは無視される。

### --bluray [H.264のみ]
Bluray用出力を行う。(デフォルト: オフ)  
Bluray互換となるよう、一部の内部パラメータを自動的に調整する。BD用エンコードの場合は必須。また、ビットレート指定系のエンコモードしか使用できない(CQP/VQPは使用できない)。

### --repartition-check
小さなpartitionからの予測を有効にする。 [H.264のみ]

### --trellis &lt;string&gt; [H.264のみ]
H.264の歪みレート最適化の適用範囲を指定する。
- auto(default)
- off
- i
- ip
- all

### --intra-refresh-cycle &lt;int&gt;
周期的イントラ更新を有効にし、更新を行うフレームの周期を指定する。

デフォルトは 0 (=無効) で、周期的イントラ更新を有効にする場合は2以上の値を指定する。

### --max-framesize &lt;int&gt;
### --max-framesize-i &lt;int&gt;
### --max-framesize-p &lt;int&gt;
フレームの最大サイズの指定(byte単位)。

--max-framesize-iはIフレームに対する指定、--max-framesize-pはP/Bフレームに対する指定。

### --no-deblock
H.264のデブロックフィルタを無効化する。[H.264]

### --tskip
transform skip の有効化。[HEVC]

### --sao &lt;string&gt;
SAOのモードの切り替え。 [HEVC]
- auto    ... デフォルト
- none    ... SAOの無効化
- luma    ... 輝度成分についてSAOを使用
- chroma  ... 色差成分についてSAOを使用
- all     ... 輝度 & 色差成分についてSAOを使用

### --ctu &lt;int&gt;
エンコードで使用するctuサイズの最大値を指定。16, 32, 64のいずれか。 [HEVC]

### --hevc-gpb
HEVCエンコードでPフレームとしてGPBを使用します。

### --no-hevc-gpb
HEVCエンコードでPフレームとしてGPBの代わりに通常のPフレームを使用します。

### --tile-row &lt;int&gt;
エンコード時の分割タイルの行数。 [AV1]

### --tile-col &lt;int&gt;
エンコード時の分割タイルの列数。 [AV1]

### --ssim
エンコード結果のSSIMを計算。

### --psnr
エンコード結果のPSNRを計算。

### --vmaf [\<param1\>=\<value1\>][,\<param2\>=\<value2\>]...
エンコード前の最終VPP出力と、エンコード後に再デコードした画像からVMAFを計算する。VMAFはCPUで計算するため、CPU負荷が高くエンコード速度が低下することがある。VMAF機能が有効なビルドとlibvmafの実行時ライブラリが必要。

- model=\<string\> (デフォルト: vmaf_v0.6.1)
  使用するVMAFモデル名またはモデルファイルのパス。
- threads=\<int\> (デフォルト: 0)
  VMAF計算に使用するCPUスレッド数。0は物理CPUコア数を自動使用する。
- subsample=\<int\> (デフォルト: 1)
  VMAFの評価間隔。1以上を指定する。
- phone_model=\<bool\> (デフォルト: false)
  phone modelを使用する。
- enable_transform=\<bool\> (デフォルト: false)
  VMAFのtransformを有効にする。`enable_transform`だけを指定した場合も有効になる。

### --no-vmaf
VMAF計算を無効にする。

libvshipを使用する品質評価オプションは実験的な実装のため、公式配布ビルドでは現在無効。


## 入出力 / 音声 / 字幕などのオプション

### --input-analyze &lt;float&gt;
libavが読み込み時に解析するファイルの時間を秒で指定。デフォルトは5。
音声トラックなどが正しく抽出されない場合、この値を大きくしてみてください(例:60)。

### --input-probesize &lt;int&gt;
libavが読み込み時に解析する最大のサイズをbyte単位で指定。

### --trim &lt;int&gt;:&lt;int&gt;[,&lt;int&gt;:&lt;int&gt;][,&lt;int&gt;:&lt;int&gt;]...
指定した範囲のフレームのみをエンコードする。

- 使用例
  ```
  例1: --trim 0:1000,2000:3000    (0～1000フレーム目, 2000～3000フレーム目をエンコード)
  例2: --trim 2000:0              (2000～最終フレームまでをエンコード)
  ```

### --seek [[&lt;int&gt;:]&lt;int&gt;:]&lt;int&gt;[.&lt;int&gt;]
書式は、hh:mm:ss.ms。"hh"や"mm"は省略可。
指定時刻からエンコードを開始する。avhw/avswではキーフレーム単位の高速なシークになる。avi/avs/vpyではその時刻のフレームから読む。正確な範囲指定を行いたい場合は[--trim](#--trim-intintintintintint)で行う。

- 使用例
  ```
  例1: --seek 0:01:15.400
  例2: --seek 1:15.4
  例3: --seek 75.4
  ```

### --seekto [[&lt;int&gt;:]&lt;int&gt;:]&lt;int&gt;[.&lt;int&gt;]
書式は、hh:mm:ss.ms。"hh"や"mm"は省略可。
エンコードの終了時刻を指定する。正確な範囲指定を行いたい場合は[--trim](#--trim-intintintintintint)で行う。

- 使用例
  ```
  例1: --seekto 0:01:15.400
  例2: --seekto 1:15.4
  例3: --seekto 75.4
  ```

### --input-format &lt;string&gt;
avhw/avswリーダー使用時に、入力のフォーマットを指定する。

### -f, --output-format &lt;string&gt;
muxerに出力フォーマットを指定して出力する。

出力フォーマットは出力拡張子から自動的に決定されるので、通常、特に指定する必要はないが、このオプションで出力フォーマットを強制できる。

### --y4m-timestamp
y4m出力の各FRAME行に、ストリーム先頭を0秒とする表示時刻を `Xts=<秒>`、表示時間を `Xdur=<秒>` の形式で付加する。表示時間を取得できないフレームでは `Xdur` を省略する。あわせてy4mヘッダに `XTIMEBASE=<num>:<den>` を書き込む。読み込み時にこのタグがあれば、そのtimebaseでVFRとして扱う。
`-c raw --output-format y4m` との併用時のみ有効。

使用可能なフォーマットは[--check-formats](#--check-formats)で確認できる。H.264/HEVCをElementary Streamで出力する場合には、"raw"を指定する。

### --video-track &lt;int&gt;
エンコード対象の映像トラックの選択。avsw/avhwリーダー使用時のみ有効。
 - 1  ... 最も高解像度の映像トラック (デフォルト)
 - 2  ... 2番目に高解像度の映像トラック
    ...
 - -1 ... 最も低解像度の映像トラック
 - -2 ... 2番目に低解像度の映像トラック

### --video-streamid &lt;int&gt;
エンコード対象の映像トラックをstream idで選択。

### --video-tag &lt;string&gt;
映像のcodec tagの指定。

- 使用例
  ```
   -o test.mp4 -c hevc --video-tag hvc1
  ```

### --video-metadata [&lt;int&gt;?]&lt;string&gt; or [&lt;int&gt;?]&lt;string&gt;=&lt;string&gt;
映像トラックのmetadataを指定する。
  - copy  ... 入力ファイルからmetadataをコピーする。 
  - clear ... do not copy metadata (デフォルト)

- 使用例
  ```
  例1: 入力ファイルからmetadataをコピー
  --video-metadata 1?copy
  
  例2: 入力ファイルからのmetadataのコピーを行わない
  --video-metadata 1?clear
  
  例3: 指定のmetadataを設定する
  --video-metadata 1?title="音声の タイトル" --video-metadata 1?language=jpn
  ```

### --video-disp-rotation &lt;auto|clear|int&gt;
表示回転行列に対応したコンテナ（MP4/MOVなど）で、出力映像の表示回転を指定する。画素は回転しない。

- `auto`（省略時の既定値）：入力の表示回転行列をそのまま引き継ぐ。
- `clear`：入力の表示回転行列をコピーしない。
- 整数：指定した角度の表示回転行列で置き換える。単位は度で、正は反時計回り。

例: `--vpp-rotate 90 --video-disp-rotation clear` で、画素を回転し、入力の表示回転を引き継がない。

### --avcodec-prms &lt;string&gt;
avcodec映像エンコーダのパラメータをkey=value形式でカンマ区切りで指定する。
このオプションは `-c av_xxx` でavcodecエンコーダを有効にした場合のみ利用可能（例：`-c av_libsvtav1`, `-c av_libvvenc`, `-c av_libvpx-vp9`）。

- 使用例
  ```
  例1: libsvtav1でプリセットとCRFを設定
  -c av_libsvtav1 --avcodec-prms "preset=6,crf=30,svtav1-params=enable-variance-boost=1:variance-boost-strength=2"
  
  例2: libvvencで品質とスレッド数を設定
  -c av_libvvenc --avcodec-prms qp=28,preset=medium,threads=4
  
  例3: libvpx-vp9で複数のパラメータを設定
  -c av_libvpx-vp9 --avcodec-prms crf=30,b=0,cpu-used=2
  ```

### --audio-copy [&lt;int/string&gt;;[,&lt;int/string&gt;]...]
音声をそのままコピーしながら映像とともに出力する。avhw/avswリーダー使用時のみ有効。

tsなどでエラーが出るなどしてうまく動作しない場合は、[--audio-codec](#--audio-codec-intstring)で一度エンコードしたほうが安定動作するかもしれない。

[&lt;int&gt;[,&lt;int&gt;]...]で、抽出する音声トラック(1,2,...)を指定したり、[&lt;string&gt;]で指定した言語の音声トラックをコピーすることもできる。
トラック番号の先頭に `!` を付けると、そのトラックを除外する (例: `!1,!3`)。
言語の先頭に `!` を付けると、それらの言語以外のすべてのトラックを選択する (例: `!eng,!jpn`)。

- 使用例
  ```
  例: 全ての音声トラックを抽出
  --audio-copy
  
  例: トラック番号#1,#2を抽出
  --audio-copy 1,2
  
  例: 日本語と英語の音声トラックを抽出
  --audio-copy jpn,eng

  例: トラック番号#1を除外して抽出
  --audio-copy !1
  ```

### --audio-codec [[&lt;int/string&gt;?]&lt;string&gt;[:&lt;string&gt;=&lt;string&gt;[,&lt;string&gt;=&lt;string&gt;]...]...]
音声をエンコードして映像とともに出力する。使用可能なコーデックは[--check-encoders](#--check-codecs---check-decoders---check-encoders)で確認できる。

[&lt;int&gt;]で音声トラック(1,2,...)を選択したり、[&lt;string&gt;]で指定した言語の音声トラックを選択することもできる。
トラック番号の先頭に `!` を付けると、そのトラックを除外する (例: `--audio-codec !1,!3?aac`)。
言語の先頭に `!` を付けると、それらの言語以外のすべてのトラックを選択する (例: `--audio-codec !eng,!jpn?copy`)。

さらに、[&lt;string&gt;=&lt;string&gt;]の形式で、音声エンコーダのオプションを指定することもできる。

- 使用例
  ```
  例1: 音声をmp3に変換
  --audio-codec libmp3lame
  
  例2: 音声の第2トラックをaacに変換
  --audio-codec 2?aac
  
  例3: 日本語の音声をaacに変換
  --audio-codec jpn?aac
  
  例4: 日本語と英語の音声をaacに変換
  --audio-codec jpn?aac --audio-codec eng?aac

  例5: 第1音声トラックを除外してaacに変換
  --audio-codec !1?aac

  例6: aacエンコーダのパラメータ"aac_coder"に低ビットレートでより高品質な"twoloop"を指定
  --audio-codec aac:aac_coder=twoloop
  ```

### --audio-encode-other-codec-only
`--audio-codec` と併用すると、入力の音声コーデックが `--audio-codec` で指定したコーデックと同じ場合は `--audio-copy` としてコピーし、異なる場合のみ `--audio-codec` に基づいてエンコードを行う。

- 使用例
  ```
  例: 入力がAACならコピー、他ならAACへエンコード
  --audio-codec aac --audio-encode-other-codec-only
  ```

### --audio-bitrate [&lt;int/string&gt;?]&lt;int&gt; or [&lt;int/string&gt;?]&lt;string&gt;:&lt;int&gt;[,&lt;string&gt;:&lt;int&gt;][,...]
音声をエンコードする際のビットレートをkbpsで指定する。

```?```の前の[&lt;int&gt;]で音声トラック(1,2,...)を選択したり、[&lt;string&gt;]で指定した言語の音声トラックを選択することもできる。

```?```の後ろの&lt;string&gt;では下記のチャンネル指定により、指定のチャンネルに対して指定値を適用することもできる。

```
mono, stereo, 2.1, 3.0, 3.0(back), 3.1, 4.0, quad, quad(side), 5.0, 5.1, 6.0, 6.0(front), hexagonal, 6.1, 6.1(front), 7.0, 7.0(front), 7.1, 7.1(wide)
```

- 使用例
  ```
  例1: --audio-bitrate 192   (音声を192kbpsで変換)
  例2: --audio-bitrate 1?320 --audio-bitrate 2?256 (音声の第1トラックを320kbpsで変換、音声の第2トラックを256kbpsで変換)
  例3: --audio-bitrate stereo:256,5.1:640 (stereoを256kbpsで、5.1chを640kbpsで変換)
  ```

### --audio-quality [&lt;int/string&gt;?]&lt;int&gt;
音声をエンコードする際の品質を指定する。値は使用するコーデックに依存する。

[&lt;int&gt;]で音声トラック(1,2,...)を選択したり、[&lt;string&gt;]で指定した言語の音声トラックを選択することもできる。

### --audio-profile [&lt;int/string&gt;?]&lt;string&gt;
音声をエンコードする際、そのプロファイルを指定する。

### --audio-stream [&lt;int/string&gt;?]{&lt;string1&gt;}[:&lt;string2&gt;]
音声チャンネルの分離・統合などを行う。
--audio-streamが指定された音声トラックは常にエンコードされる。(コピー不可)
,(カンマ)で区切ることで、入力の同じトラックから複数のトラックを生成できる。

- **書式**  
  &lt;int&gt;に処理対象のトラックを指定する。
  
  &lt;string1&gt;に入力として使用するチャンネルを指定する。省略された場合は入力の全チャンネルを使用する。
  
  &lt;string2&gt;に出力チャンネル形式を指定する。省略された場合は、&lt;string1&gt;のチャンネルをすべて使用する。

- 使用例
  ```
  例1: --audio-stream FR,FL
  デュアルモノから左右のチャンネルを2つのモノラル音声に分離する。
  
  例2: --audio-stream :stereo
  どんな音声もステレオに変換する。
  
  例3: --audio-stream 2?5.1,5.1:stereo
  入力ファイルの第２トラックを、5.1chの音声を5.1chとしてエンコードしつつ、ステレオにダウンミックスしたトラックを生成する。
  実際に使うことがあるかは微妙だが、書式の紹介例としてはわかりやすいかと。
  ```

- **使用できる記号**  
  ```
  mono       = FC
  stereo     = FL + FR
  2.1        = FL + FR + LFE
  3.0        = FL + FR + FC
  3.0(back)  = FL + FR + BC
  3.1        = FL + FR + FC + LFE
  4.0        = FL + FR
  4.0        = FL + FR + FC + BC
  quad       = FL + FR + BL + BR
  quad(side) = FL + FR + SL + SR
  5.0        = FL + FR + FC + SL + SR
  5.1        = FL + FR + FC + LFE + SL + SR
  6.0        = FL + FR + FC + BC + SL + SR
  6.0(front) = FL + FR + FLC + FRC + SL + SR
  hexagonal  = FL + FR + FC + BL + BR + BC
  6.1        = FL + FR + FC + LFE + BC + SL + SR
  6.1(front) = FL + FR + LFE + FLC + FRC + SL + SR
  7.0        = FL + FR + FC + BL + BR + SL + SR
  7.0(front) = FL + FR + FC + FLC + FRC + SL + SR
  7.1        = FL + FR + FC + LFE + BL + BR + SL + SR
  7.1(wide)  = FL + FR + FC + LFE + FLC + FRC + SL + SR
  ```

### --audio-samplerate [&lt;int/string&gt;?]&lt;int&gt;
音声のサンプリング周波数をHzで指定する。
[&lt;int&gt;]で音声トラック(1,2,...)を選択したり、[&lt;string&gt;]で指定した言語の音声トラックを選択することもできる。

- 使用例
  ```
  例1: --audio-bitrate 44100   (音声を44100Hzに変換)
  例2: --audio-bitrate 2?22050 (音声の第2トラックを22050Hzに変換)
  ```

### --audio-resampler &lt;string&gt;
音声チャンネルのmixやサンプリング周波数変換に使用されるエンジンの指定。
- swr  ... swresampler (デフォルト)
- soxr ... sox resampler (libsoxr)

### --audio-delay [&lt;int/string&gt;?]&lt;float&gt;
音声に設定する遅延をms単位で指定する。[&lt;int&gt;]で音声トラック(1,2,...)を選択したり、[&lt;string&gt;]で指定した言語の音声トラックを選択することもできる。

### --audio-file [&lt;int&gt;][&lt;string&gt;?]&lt;string&gt;
指定したパスに音声を抽出する。出力フォーマットは出力拡張子から自動的に決定する。avhw/avswリーダー使用時のみ有効。

[&lt;int&gt;]で音声トラック(1,2,...)を選択したり、[&lt;string&gt;]で指定した言語の音声トラックを選択することもできる。

- 使用例
  ```
  例: test_out2.aacにトラック番号#2を抽出
  --audio-file 2?"test_out2.aac"
  ```

[&lt;string&gt;]では、出力フォーマットを指定することができる。

- 使用例
  ```
  例: 拡張子なしでもadtsフォーマットで出力
  --audio-file 2?adts:"test_out2"  
  ```

### --audio-filter [&lt;int/string&gt;?]&lt;string&gt;
音声に音声フィルタを適用する。適用可能なフィルタは[こちら](https://ffmpeg.org/ffmpeg-filters.html#Audio-Filters)。

[&lt;int&gt;]で音声トラック(1,2,...)を選択したり、[&lt;string&gt;]で指定した言語の音声トラックを選択することもできる。

- 使用例
  ```
  例1: --audio-filter volume=0.2     (音量を下げる例)
  例2: --audio-filter 2?volume=-4db  (第2トラックの音量を下げる例)
  ```

### --audio-disposition [&lt;int/string&gt;?]&lt;string&gt;[,&lt;string&gt;][]...
音声のdispositionを指定する。

[&lt;int&gt;]で音声トラック(1,2,...)を選択したり、[&lt;string&gt;]で指定した言語の音声トラックを選択することもできる。

- 指定可能なdisposition
  ```
   default
   dub
   original
   comment
   lyrics
   karaoke
   forced
   hearing_impaired
   visual_impaired
   clean_effects
   attached_pic
   captions
   descriptions
   dependent
   metadata
   copy
  ```

- 使用例
  ```
  例:
  --audio-disposition 2?default,forced
  ```

### --audio-metadata [&lt;int/string&gt;?]&lt;string&gt; or [&lt;int/string&gt;?]&lt;string&gt;=&lt;string&gt;
音声トラックのmetadataを指定する。
  - copy  ... 入力ファイルからmetadataをコピーする。 (デフォルト)
  - clear ... do not copy metadata

[&lt;int&gt;]で音声トラック(1,2,...)を選択したり、[&lt;string&gt;]で指定した言語の音声トラックを選択することもできる。

- 使用例
  ```
  例1: 入力ファイルからmetadataをコピー
  --audio-metadata 1?copy
  
  例2: 入力ファイルからのmetadataのコピーを行わない
  --audio-metadata 1?clear
  
  例3: 指定のmetadataを設定する
  --audio-metadata 1?title="音声の タイトル" --audio-metadata 1?language=jpn
  ```

### --audio-bsf [&lt;int/string&gt;?]&lt;string&gt;
音声トラックにbitstream filterを適用する。使用可能なフィルタは、[こちら](https://ffmpeg.org/ffmpeg-bitstream-filters.html)の中から選択可能。

### --audio-ignore-decode-error &lt;int&gt;
指定した連続する音声のデコードエラーの数をカウントし、閾値以内ならエラーを無視して処理を継続し、エラーの箇所は無音に置き換える。

デフォルトは10。 0とすれば、1回でもデコードエラーが起これば処理を中断してエラー終了する。

### --audio-source &lt;string&gt;[:[{&lt;int&gt;?}][;&lt;param1&gt;=&lt;value1&gt;...]/[]...]
外部音声ファイルをmuxする。

- **ファイルのパラメータ**
  - format=&lt;string&gt;  
    入力ファイルのフォーマットを指定する。
  - input_opt=&lt;string&gt;  
    入力ファイル用のオプションを指定する。

- **トラックのパラメータ**
  - copy  
    音声トラックをそのままコピーする。
  
  - codec=&lt;string&gt;  
    音声トラックを指定のコーデックにエンコードする。
  
  - profile=&lt;string&gt;  
    音声エンコード時のプロファイルを指定する。
  
  - bitrate=&lt;int&gt;  
    音声エンコード時のビットレートをkbps単位で指定する。
    
  - samplerate=&lt;int&gt;  
    音声エンコード時のサンプリングレートをHz単位で指定する。
    
  - delay=&lt;int&gt;  
    音声を指定した時間遅延させる。(ms単位)
  
  - dec_prm=&lt;string&gt;  
    音声デコード時のパラメータを指定する。
  
  - enc_prm=&lt;string&gt;  
    音声エンコード時のパラメータを指定する。
  
  - filter=&lt;string&gt;  
    音声エンコード時のフィルタを指定する。
    
  - disposition=&lt;string&gt;  
    音声のdispositionを指定する。
    
  - metadata=&lt;string1&gt;=&lt;string2&gt;  
    音声のmetadataを指定する。
  
  - bsf=&lt;string&gt;  
    音声に適用するbitstream filterを指定する。

- 使用例
  ```
  例1: --audio-source "<audio_file>:copy"
  例2: --audio-source "<audio_file>:codec=aac"
  例3: --audio-source "<audio_file>:1?codec=aac;bitrate=256/2?codec=aac;bitrate=192;metadata=language=jpn;disposition=default,forced"
  例4: --audio-source "hw:1:format=alsa/codec=aac;bitrate=256"
  ```

### --chapter &lt;string&gt;
指定したチャプターファイルを読み込み反映させる。
nero形式、apple形式、matroska形式に対応する。--chapter-copyとは併用できない。

- nero形式  
  ```
  CHAPTER01=00:00:39.706
  CHAPTER01NAME=chapter-1
  CHAPTER02=00:01:09.703
  CHAPTER02NAME=chapter-2
  CHAPTER03=00:01:28.288
  CHAPTER03NAME=chapter-3
  ```

- apple形式 (UTF-8であること)  
  ```
  <?xml version="1.0" encoding="UTF-8" ?>
    <TextStream version="1.1">
     <TextStreamHeader>
      <TextSampleDescription>
      </TextSampleDescription>
    </TextStreamHeader>
    <TextSample sampleTime="00:00:39.706">chapter-1</TextSample>
    <TextSample sampleTime="00:01:09.703">chapter-2</TextSample>
    <TextSample sampleTime="00:01:28.288">chapter-3</TextSample>
    <TextSample sampleTime="00:01:28.289" text="" />
  </TextStream>
  ```

- matroska形式 (UTF-8であること)  
  [その他のサンプル&gt;&gt;](https://github.com/nmaier/mkvtoolnix/blob/master/examples/example-chapters-1.xml)
  ```
  <?xml version="1.0" encoding="UTF-8"?>
  <Chapters>
    <EditionEntry>
      <ChapterAtom>
        <ChapterTimeStart>00:00:00.000</ChapterTimeStart>
        <ChapterDisplay>
          <ChapterString>chapter-0</ChapterString>
        </ChapterDisplay>
      </ChapterAtom>
      <ChapterAtom>
        <ChapterTimeStart>00:00:39.706</ChapterTimeStart>
        <ChapterDisplay>
          <ChapterString>chapter-1</ChapterString>
        </ChapterDisplay>
      </ChapterAtom>
      <ChapterAtom>
        <ChapterTimeStart>00:01:09.703</ChapterTimeStart>
        <ChapterDisplay>
          <ChapterString>chapter-2</ChapterString>
        </ChapterDisplay>
      </ChapterAtom>
      <ChapterAtom>
        <ChapterTimeStart>00:01:28.288</ChapterTimeStart>
        <ChapterTimeEnd>00:01:28.289</ChapterTimeEnd>
        <ChapterDisplay>
          <ChapterString>chapter-3</ChapterString>
        </ChapterDisplay>
      </ChapterAtom>
    </EditionEntry>
  </Chapters>
  ```

### --chapter-copy
チャプターをコピーする。

### --chapter-no-trim
チャプター読み込みの際、trimを反映させず、そのまま適用する。

### --key-on-chapter
各チャプターの開始時刻以降で最初に表示されるフレームをキーフレームにする。`--chapter`で指定したチャプターか、入力ファイルのチャプターを使う。
`--backend vaapi`、`--codec raw`、および出力範囲を変更する`--trim`とは併用できない。`--parallel`は警告を出して無効になる。

### --keyfile &lt;string&gt;
ファイルに1行ずつ記載した0始まりの入力フレーム番号と一致するフレームをキーフレームにする。フィルタで同じ入力フレームが複数の出力フレームになった場合は、最初の出力フレームに適用する。
`--backend vaapi`、`--codec raw`、および出力範囲を変更する`--trim`とは併用できない。`--parallel`は警告を出して無効になる。

どちらのオプションも、指定位置で必要に応じてエンコーダを再初期化する。

### --sub-source &lt;string&gt;[:{&lt;int&gt;?}[;&lt;param1&gt;=&lt;value1&gt;]...]...
指定のファイルから字幕を読み込みmuxする。

- **ファイルのパラメータ**
  - format=&lt;string&gt;  
    入力ファイルのフォーマットを指定する。
  - input_opt=&lt;string&gt;  
    入力ファイル用のオプションを指定する。

- **トラックのパラメータ**
  - disposition=&lt;string&gt;  
    字幕のdispositionを指定する。
    
  - metadata=&lt;string1&gt;=&lt;string2&gt;  
    字幕のmetadataを指定する。
  
  - bsf=&lt;string&gt;  
    字幕に適用するbitstream filterを指定する。
  
- 使用例
  ```
  例1: --sub-source "<sub_file>"
  例2: --sub-source "<sub_file>:disposition=default,forced;metadata=language=jpn"
  ```

### --sub-copy [&lt;int/string&gt;;[,&lt;int/string&gt;]...]
字幕をコピーする。avhw/avswリーダー使用時のみ有効。

[&lt;int&gt;[,&lt;int&gt;]...]で、抽出する字幕トラック(1,2,...)を指定したり、[&lt;string&gt;[,&lt;string&gt;]...]で指定した言語の字幕トラックをコピーすることもできる。
トラック番号の先頭に `!` を付けると、そのトラックを除外する (例: `!1,!3`)。
言語の先頭に `!` を付けると、それらの言語以外のすべてのトラックを選択する (例: `!eng,!jpn`)。

対応する字幕は、PGS/srt/txt/ttxtなど。

- 使用例
  ```
  例: 全ての字幕トラックをコピー
  --sub-copy
  
  例: 字幕トラック #1と#2をコピー
  --sub-copy 1,2
  
  例: 日本語と英語の音声トラックを抽出
  --sub-copy jpn,eng

  例: 字幕トラック#1を除外してコピー
  --sub-copy !1
  ```

### --sub-codec [[&lt;int/string&gt;?]&lt;string&gt;]
字幕を指定したコーデックへ変換する。トラック番号または言語による選択と、先頭に `!` を付けた除外指定を使用できる。

- 使用例
  ```
  例: 字幕トラック#1を除外してassへ変換
  --sub-codec !1?ass
  ```

### --sub-disposition [&lt;int/string&gt;?]&lt;string&gt;[,&lt;string&gt;][]...
字幕のdispositionを指定する。

- 指定可能なdisposition
  ```
   default
   dub
   original
   comment
   lyrics
   karaoke
   forced
   hearing_impaired
   visual_impaired
   clean_effects
   attached_pic
   captions
   descriptions
   dependent
   metadata
   copy
  ```

### --sub-metadata [&lt;int/string&gt;?]&lt;string&gt; or [&lt;int/string&gt;?]&lt;string&gt;=&lt;string&gt;
字幕トラックのmetadataを指定する。
  - copy  ... 入力ファイルからmetadataをコピーする。 (デフォルト)
  - clear ... do not copy metadata

- 使用例
  ```
  例1: 入力ファイルからmetadataをコピー
  --sub-metadata 1?copy
  
  例2: 入力ファイルからのmetadataのコピーを行わない
  --sub-metadata 1?clear
  
  例3: 指定のmetadataを設定する
  --sub-metadata 1?title="字幕の タイトル" --sub-metadata 1?language=jpn
  ```

### --sub-bsf [&lt;int/string&gt;?]&lt;string&gt;
字幕トラックにbitstream filterを適用する。使用可能なフィルタは、[こちら](https://ffmpeg.org/ffmpeg-bitstream-filters.html)の中から選択可能。

### --data-copy [&lt;int/string&gt;[,&lt;int/string&gt;]...]
データストリームをコピーする。avhw/avswリーダー使用時のみ有効。
トラック番号または言語で対象を選択できる。先頭に `!` を付けると、そのトラック番号または言語を除外する (例: `!1,!3`, `!eng,!jpn`)。

### --attachment-copy [&lt;int&gt;[,&lt;int&gt;]...]
attachmentストリームをコピーする。avhw/avswリーダー使用時のみ有効。


### --attachment-source &lt;string&gt;[:{&lt;int&gt;?}[;&lt;param1&gt;=&lt;value1&gt;]...]...
指定のファイルを読み込み、attachmentとしてmuxする。

- **params** 
  - metadata=&lt;string1&gt;=&lt;string2&gt;  
    attachmentのmetadataの指定。特に、mimetypeの指定は必須。
  
- 使用例
  ```
  例1: --attachment-source <png_file>:metadata=mimetype=image/png
  例2: --attachment-source <font_file>:metadata=mimetype=application/x-truetype-font
  ```

### --input-option &lt;string1&gt;:&lt;string2&gt;
avsw/avhwでの読み込み時にオプションパラメータを渡す。&lt;string1&gt;にオプション名、&lt;string2&gt;にオプションの値を指定する。

- 使用例
  ```
  例: Blurayのplaylist 1を読み込み
  -i bluray:D:\ --input-option playlist:1
  ```

### -m, --mux-option &lt;string1&gt;:&lt;string2&gt;
mux時にオプションパラメータを渡す。&lt;string1&gt;にオプション名、&lt;string2&gt;にオプションの値を指定する。

- 使用例
  ```
  例: HLS用の出力
  -i <input> -o test.m3u8 -f hls -m hls_time:5 -m hls_segment_filename:test_%03d.ts --gop-len 30
  
  例: "default"として設定されている字幕トラックがない場合に、自動的に"default"が付与されるのを抑止しする (mkvのみ)
  -m default_mode:infer_no_subs
  ```

### --metadata &lt;string&gt; or &lt;string&gt;=&lt;string&gt;
出力ファイルの(グローバルな)metadataを指定する。
  - copy  ... 入力ファイルからmetadataをコピーする。 (デフォルト)
  - clear ... do not copy metadata

- 使用例
  ```
  例1: 入力ファイルからmetadataをコピー
  --metadata copy
  
  例2: 入力ファイルからのmetadataのコピーを行わない
  --metadata clear
  
  例3: 指定のmetadataを設定する
  --metadata title="動画の タイトル" --metadata language=jpn
  ```

### --avsync &lt;string&gt;
  - auto (default)  

  - forcecfr  
    入力ptsを見ながら、CFRに合うようフレームの水増し・間引きを行い、音声との同期が維持できるようにする。主に、入力がvfrやRFFなどのときに音ズレしてしまう問題への対策。また、--trimとは併用できない。

  - vfr  
    入力に従い、フレームのタイムスタンプをそのまま引き渡す。avsw/avhwリーダによる読み込みの時のみ使用可能。
    
### --timestamp-passthrough  

オリジナルのタイムスタンプをそのまま引き渡す。```--avsync vfr```が自動的に指定される。
    
### --muxer-add-cmd
Muxer metadataの `encoding_tool` に、入力パラメータのコマンドラインを追記します。

### --timecode [&lt;string&gt;]  
  指定のパスにtimecodeファイルを出力する。パスを省略した場合には、"&lt;出力ファイル名&gt;.timecode.txt"に出力する。

### --tcfile-in &lt;string&gt;  
timecodeファイルを読み取り、入力フレームのタイムスタンプを設定する。avhw以外の読み込みで使用可能。

### --timebase &lt;int&gt;/&lt;int&gt;  
時間刻みを設定する。timecodeファイルを読み取り時の時間精度にも使用される。

### --input-hevc-bsf &lt;string&gt;  
switch hevc bitstream filter used for hw decoder input. (for debug purpose)
- パラメータ

  - internal  
    内蔵の実装を使用する。 (default)

  - libavcodec  
    libavcodec の hevc_mp4toannexb bitstream filter を使用する。

### --adapt-resolution &lt;int&gt;x&lt;int&gt;

入力途中の解像度変更に備えて、入力サーフェスを指定した最大解像度で確保する。
解像度変更後の映像は起動時の出力解像度へリサイズされるため、出力解像度は変化しない。
未指定時は起動時の入力解像度が最大値となる。指定値は起動時の入力解像度以上である必要がある。
`--backend vaapi` では avsw 入力 (自動選択を含む) と OpenCL が必要。エンコーダの解像度は固定したまま、OpenCL で変更を吸収する。

### --input-pixel-format &lt;string&gt;
avdeviceで使用する "pixel_format" の設定。(それ以外での用途での使用は想定していません)

### --offset-video-dts-advance  
先頭のdtsが0になるよう、Bフレームによる遅延の分だけtimestampを補正します。

### --allow-other-negative-pts  
音声・字幕において負のtimestampを許容する。原則デバッグ用。

## vppオプション

エンコード前にフィルタ処理を追加するオプションです。

### vppフィルタの適用順

vppフィルタの適用順は固定で、コマンドラインの順序によらず下記順番で適用されます。

- フィルター一覧
  - [--vpp-colorspace](#--vpp-colorspace-param1value1param2value2)
  - [--vpp-libplacebo-tonemapping](#--vpp-libplacebo-tonemapping-param1value1param2value2)
  - [--vpp-rff](#--vpp-rff)
  - [--vpp-delogo](#--vpp-delogo-stringparam1value1param2value2)
  - [--vpp-afs](#--vpp-afs-param1value1param2value2)
  - [--vpp-nnedi](#--vpp-nnedi-param1value1param2value2)
  - [--vpp-bwdif](#--vpp-bwdif-param1value1)
  - [--vpp-yadif](#--vpp-yadif-param1value1)
  - [--vpp-rtgmc](#--vpp-rtgmc-param1value1)
  - [--vpp-rtgmc-bob](#--vpp-rtgmc-bob-param1value1)
  - [--vpp-rtgmc-search-prefilter](#--vpp-rtgmc-search-prefilter-param1value1)
  - [--vpp-rtgmc-edi](#--vpp-rtgmc-edi-param1value1)
  - [--vpp-rtgmc-retouch](#--vpp-rtgmc-retouch-param1value1)
  - [--vpp-rtgmc-shimmer-repair](#--vpp-rtgmc-shimmer-repair-param1value1)
  - [--vpp-rtgmc-primitive](#--vpp-rtgmc-primitive-param1value1)
  - [--vpp-degrain](#--vpp-degrain-param1value1)
  - [--vpp-kfm](#--vpp-kfm-param1value1param2value2)
  - [--vpp-decomb](#--vpp-decomb-param1value1param2value2)
  - [--vpp-deinterlace](#--vpp-deinterlace-string)
  - [--vpp-ivtc](#--vpp-ivtc-param1value1param2value2)
  - [--vpp-decimate](#--vpp-decimate-param1value1param2value2)
  - [--vpp-mpdecimate](#--vpp-mpdecimate-param1value1param2value2)
  - [--vpp-convolution3d](#--vpp-convolution3d-param1value1param2value2)
  - [--vpp-smooth](#--vpp-smooth-param1value1param2value2)
  - [--vpp-denoise-dct](#--vpp-denoise-dct-param1value1param2value2)
  - [--vpp-bm3d](#--vpp-bm3d-param1value1param2value2)
  - [--vpp-fft3d](#--vpp-fft3d-param1value1param2value2)
  - [--vpp-msmooth](#--vpp-msmooth-param1value1param2value2)
  - [--vpp-nlmeans](#--vpp-nlmeans-param1value1param2value2)
  - [--vpp-knn](#--vpp-knn-param1value1param2value2)
  - [--vpp-pmd](#--vpp-pmd-param1value1param2value2)
  - [--vpp-hqdn3d](#--vpp-hqdn3d-param1value1param2value2)
  - [--vpp-descale](#--vpp-descale-param1value1param2value2)
  - [--vpp-denoise](#--vpp-denoise-int-or-param1value1param2value2)
  - [--vpp-image-stab](#--vpp-image-stab-string)
  - [--vpp-mctf](#--vpp-mctf-auto-or-int)
  - [--vpp-subburn](#--vpp-subburn-param1value1param2value2)
  - [--vpp-libplacebo-shader](#--vpp-libplacebo-shader-param1value1param2value2)
  - [--vpp-resize](#--vpp-resize-string)
  - [--vpp-unsharp](#--vpp-unsharp-param1value1param2value2)
  - [--vpp-vinverse](#--vpp-vinverse-param1value1param2value2)
  - [--vpp-chromashift](#--vpp-chromashift-param1value1param2value2)
  - [--vpp-deblock](#--vpp-deblock-param1value1param2value2)
  - [--vpp-deflicker](#--vpp-deflicker-param1value1param2value2)
  - [--vpp-autolevels](#--vpp-autolevels-param1value1param2value2)
  - [--vpp-stab](#--vpp-stab-param1value1param2value2)
  - [--vpp-colorfix](#--vpp-colorfix-param1value1param2value2)
  - [--vpp-dehalo](#--vpp-dehalo-param1value1param2value2)
  - [--vpp-finedehalo](#--vpp-finedehalo-param1value1param2value2)
  - [--vpp-hqdering](#--vpp-hqdering-param1value1param2value2)
  - [--vpp-mosquitonr](#--vpp-mosquitonr-param1value1param2value2)
  - [--vpp-edgelevel](#--vpp-edgelevel-param1value1param2value2)
  - [--vpp-msharpen](#--vpp-msharpen-param1value1param2value2)
  - [--vpp-cas](#--vpp-cas-param1value1param2value2)
  - [--vpp-warpsharp](#--vpp-warpsharp-param1value1param2value2)
  - [--vpp-detailsharpen](#--vpp-detailsharpen-param1value1param2value2)
  - [--vpp-maa](#--vpp-maa-param1value1param2value2)
  - [--vpp-detail-enhance ](#--vpp-detail-enhance-int)
  - [--vpp-transform/rotate](#--vpp-rotate-int)
  - [--vpp-softlight](#--vpp-softlight-param1value1param2value2)
  - [--vpp-curves](#--vpp-curves-param1value1param2value2)
  - [--vpp-tweak](#--vpp-tweak-param1value1param2value2)
  - [--vpp-deband](#--vpp-deband-param1value1param2value2)
  - [--vpp-libplacebo-deband](#--vpp-libplacebo-deband-param1value1param2value2)
  - [--vpp-padding](#--vpp-pad-intintintint)
  - [--vpp-overlay](#--vpp-overlay-param1value1param2value2)
  - [--vpp-perc-pre-enc](#--vpp-perc-pre-enc)
  - [--vpp-mfx-insert-clcopy](#--vpp-mfx-insert-clcopy)
  - [--vpp-anime4k-shader](#--vpp-anime4k-shader-param1value1param2value2)
  - [--vpp-onnx](#--vpp-onnx-param1value1param2value2)
  - [--vpp-onnx-deint](#--vpp-onnx-deint-param1value1param2value2)
  - [--vpp-vhs-restore](#--vpp-vhs-restore-param1value1param2value2)
  - [--vpp-onnx-model-dir](#--vpp-onnx-model-dir-string)
  - [--vpp-onnx-cache-dir](#--vpp-onnx-cache-dir-string)
  - [--vpp-ai-frameinterp](#--vpp-ai-frameinterp-param1value1param2value2)

### --vpp-colorspace [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]  
色空間変換を行う。x64版のみ使用可能。  
パラメータに"input"を指定すると、入力ファイルの値を参照できる。(avhww/avsw読み込みのみ)

- **パラメータ**
  - matrix=&lt;from&gt;:&lt;to&gt;  
    
    ```
      bt709, smpte170m, bt470bg, smpte240m, YCgCo, fcc, GBR, bt2020nc, bt2020c, auto
    ```
  
  - colorprim=&lt;from&gt;:&lt;to&gt;  
    ```
      bt709, smpte170m, bt470m, bt470bg, smpte240m, film, bt2020, auto
    ```
  
  - transfer=&lt;from&gt;:&lt;to&gt;  
    ```
      bt709, smpte170m, bt470m, bt470bg, smpte240m, linear,
      log100, log316, iec61966-2-4, iec61966-2-1,
      bt2020-10, bt2020-12, smpte2084, arib-std-b67, auto
    ```
  
  - range=&lt;from&gt;:&lt;to&gt;  
    ```
      limited, full, auto
    ```
  
  - lut3d=&lt;string&gt;  
    3D LUTを適用する。(.cubeファイルのみの対応)
    
  - lut3d_interp=&lt;string&gt;  
    ```
    nearest, trilinear, tetrahedral, pyramid, prism
    ```
  
  - hdr2sdr=&lt;string&gt;  
    tone-mappingを指定してHDRからSDRへの変換を行う。 
    
    - none  (デフォルト)  
      hdr2sdrの処理を行うない。
  
    - hable    
      明部と暗部のディテールの両方をバランスよく保ちながら変換する。(ただし、やや暗めになる)
      下記のhable tone-mappingの式のパラメータ(a,b,c,d,e,f)の指定も可能。
  
      hable(x) = ( (x * (a*x + c*b) + d*e) / (x * (a*x + b) + d*f) ) - e/f  
      output = hable( input ) / hable( (source_peak / ldr_nits) )
      
      デフォルト: a = 0.22, b = 0.3, c = 0.1, d = 0.2, e = 0.01, f = 0.3
  
    - mobius  
      なるべく画面の明るさやコントラストを維持した変換を行うが、明部のディテールがつぶれる可能性がある。
     
      - transition=&lt;float&gt;  (デフォルト: 0.3)  
        線形変換から mobius tone mappingに移行する分岐点。  
      - peak=&lt;float&gt;  (デフォルト: 1.0)  
        reference peak brightness
    
    - reinhard  
      - contrast=&lt;float&gt;  (デフォルト: 0.5)  
        local contrast coefficient  
      - peak=&lt;float&gt;  (デフォルト: 1.0)  
        reference peak brightness
        
    - bt2390  
      BT.2390で規定されるtone mapping。

    - bt2446a  
      BT.2020非一定輝度のHLGを、ITU-R BT.2446方式AでBT.709へ変換する。  
      source_peak=1000、ldr_nits=100だけに対応し、それ以外はエラーになる。  
      approx_gamma、scene_ref、desat_*は使わない。desat_*を指定しても色補正には反映されない。  
      --vpp-libplacebo-tonemappingとの併用、およびSDR出力と矛盾するHDRメタデータの明示指定はエラーになる。copy指定のHDRメタデータは出力へ引き継がない。

    - bt2446a-preview  
      bt2446aに、HLGの75%基準白がSDRの90nitになる固定の明るさ補正と、80nit以上の肩処理を加える。
  
  
  - source_peak=&lt;float&gt;  (デフォルト: 1000.0)  
  
  - ldr_nits=&lt;float&gt;  (デフォルト: 100.0)  
  
  - desat_base=&lt;float&gt;  (デフォルト: 0.18)  
    hdr2sdrで使用されるdesaturation処理のオフセット。
  
  - desat_strength=&lt;float&gt;  (デフォルト: 0.75)  
    hdr2sdrで使用されるdesaturation処理の強度。0.0では処理が無効化され、1.0では明るい色は白くなる。
  
  - desat_exp=&lt;float&gt;  (デフォルト: 1.5)  
    hdr2sdrで使用されるdesaturation処理の指数で、どのくらいの明るさから処理が行われるかを制御する。
    低めの値では、より積極的に処理が行われる。

- 使用例
  ```
  例1: BT.709(fullrange) -> BT.601 への変換
  --vpp-colorspace matrix=smpte170m:bt709,range=full:limited
  
  例2: hdr2sdrの使用 (hable tone-mapping)
  --vpp-colorspace hdr2sdr=hable,source_peak=1000.0,ldr_nits=100.0
  
  例3: hdr2sdr使用時の追加パラメータの指定例 (下記例ではデフォルトと同じ意味)
  --vpp-colorspace hdr2sdr=hable,source_peak=1000.0,ldr_nits=100.0,a=0.22,b=0.3,c=0.1,d=0.2,e=0.01,f=0.3

  例4: BT.2446方式Aに基準白補正を付けてHLGをBT.709へ変換する
  --vpp-colorspace hdr2sdr=bt2446a-preview

  例5: 入力の色情報を明示する
  --vpp-colorspace hdr2sdr=bt2446a-preview,matrix=bt2020nc:bt709,colorprim=bt2020:bt709,transfer=arib-std-b67:bt709,range=limited:limited
  ```



### --vpp-libplacebo-tonemapping [&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;],...

[libplacebo](https://code.videolan.org/videolan/libplacebo)を使用したトーンマッピングを行います。Windowsでのみ対応しています。

- **パラメータ**
  - src_csp=&lt;string&gt;  
    入力の色空間を指定します。
    ```
    auto, sdr, hdr10, hlg, dovi, rgb
    ```
  
  - dst_csp=&lt;string&gt;  
    出力の色空間を指定します。
    ```
    auto, sdr, hdr10, hlg, dovi, rgb
    ```

  - src_max=&lt;float&gt;  
    入力の最大輝度 (nits)。(デフォルト: 自動、可能なら入力ファイルから情報を取得、できない場合は 1000.0 (HDR) / 203.0 (SDR))
  - src_min=&lt;float&gt;  
    入力の最小輝度 (nits)。(デフォルト: 自動、可能なら入力ファイルから情報を取得、できない場合は 0.005 (HDR) / 0.2023 (SDR))
  - dst_max=&lt;float&gt;  
    出力の最大輝度 (nits)。(デフォルト: 自動、可能ならパラメータから情報を取得、できない場合は 1000.0 (HDR) / 203.0 (SDR))
  - dst_min=&lt;float&gt;  
    出力の最小輝度 (nits)。(デフォルト: 自動、可能ならパラメータから情報を取得、できない場合は 0.005 (HDR) / 0.2023 (SDR))
  - dynamic_peak_detection=&lt;bool&gt;  
    HDRトーンマッピングの品質を最適化するための統計の計算を有効にします。デフォルト: true
  - smooth_period=&lt;float&gt;  
    スムージング係数。デフォルト: 20.0
  - scene_threshold_low=&lt;float&gt;  
    シーン変更検出の下限閾値 (dB)。デフォルト: 1.0
  - scene_threshold_high=&lt;float&gt;  
    シーン変更検出の上限閾値 (dB)。デフォルト: 3.0
  - percentile=&lt;float&gt;  
    輝度ヒストグラムの考慮するパーセンタイル。デフォルト: 99.995
  - black_cutoff=&lt;float&gt;  
    黒レベルのカットオフ強度 (PQ%)。デフォルト: 1.0
  - gamut_mapping=&lt;string&gt;  
    ガンママッピングモード。 (デフォルト: perceptual)
    ```
    clip, perceptual, softclip, relative, saturation, absolute, desaturate, darken, highlight, linear
    ```

  - tonemapping_function=&lt;string&gt;  
    トーンマッピング関数。 (デフォルト: bt2390)
    ```
    clip, st2094-40, st2094-10, bt2390, bt2446a, spline, reinhard, mobius, hable, gamma, linear, linearlight
    ```

  - tonemapping_function=st2094-40, st2094-10, splineの場合  
  
    - knee_adaptation=&lt;float&gt;   (float, 0.0 - 1.0, デフォルト: 0.4)  
      PQ空間における入力と出力の平均輝度の比率としてニーポイントを設定します。
      - 1.0: 常に入力シーンの平均を調整された出力の平均に適応させます
      - 0.0: シーンの輝度を一切変更しません
    
    - knee_min=&lt;float&gt;   (0.0 - 0.5, デフォルト: 0.1)  
      PQ輝度範囲の比率における最小ニーポイント。
    
    - knee_max=&lt;float&gt;   (0.5 - 1.0, デフォルト: 0.8)  
      PQ輝度範囲の比率における最大ニーポイント。
    
    - knee_default=&lt;float&gt;   (knee_min - knee_max, デフォルト: 0.4)  
      入力シーンの平均メタデータが利用できない場合に使用されるデフォルトのニーポイント。
  
  - tonemapping_function=bt2390の場合

    - knee_offset=&lt;float&gt;   (0.5 - 2.0, デフォルト: 1.0)  
      ニーポイントのオフセット。
  
  - tonemapping_function=splineの場合

    - slope_tuning=&lt;float&gt;   (0.0 - 10.0, デフォルト: 1.5)  
      スプライン曲線の傾きの係数。
    
    - slope_offset=&lt;float&gt;   (0.0 - 1.0, デフォルト: 0.2)  
      スプライン曲線の傾きのオフセット。
    
    - spline_contrast=&lt;float&gt;   (0.0 - 1.5, デフォルト: 0.5)  
      スプライン関数のコントラスト。高い値は中間調を保持しますが、影や高輝度部分の詳細を失う可能性があります。
  
  - tonemapping_function=reinhardの場合

    - reinhard_contrast=&lt;float&gt;   (0.0 - 1.0, デフォルト: 0.5)  
      reinhard関数のディスプレイピークにおけるコントラスト係数。
  
  - tonemapping_function=mobius, gammaの場合

    - linear_knee=&lt;float&gt;   (0.0 - 1.0, デフォルト: 0.3)  
  
  - tonemapping_function=linear, linearlightの場合

    - exposure=&lt;float&gt;   (0.0 - 10.0, デフォルト: 1.0)  
      適用される線形露出/ゲイン。
  - metadata=&lt;int&gt;  
    トーンマッピングに使用するデータソース。
    ```
    any, none, hdr10, hdr10plus, cie_y
    ```

  - contrast_recovery=&lt;float&gt;  
    コントラスト回復強度。デフォルト: 0.3
  - contrast_smoothness=&lt;float&gt;  
    コントラスト回復のローパスカーネルサイズ。デフォルト: 3.5
  - inverse_tone_mapping=&lt;bool&gt;  
    Inverse tone mapping. デフォルト: false
  - visualize_lut=&lt;bool&gt;  
    トーンマッピングカーブ/LUTを可視化します。デフォルト: false
  - show_clipping=&lt;bool&gt;  
    クリップされたピクセルを可視化します。デフォルト: false
  - use_dovi=&lt;bool&gt;  
    Dolby Vision RPUをST2086メタデータとして使用するかどうか。デフォルト: auto (Dolby Visionからトーンマッピングする場合に有効)
  - dst_pl_transfer=&lt;string&gt;  
    出力の転送関数。```dst_pl_colorprim```と一緒に使用する必要があります。
    ```
    unknown, srgb, bt1886, linear, gamma18, gamma20, gamma22, gamma24, gamma26, gamma28,
    prophoto, st428, pq, hlg, vlog, slog1, slog2
    ```

  - dst_pl_colorprim=&lt;string&gt;  
    出力の色域。```dst_pl_transfer```と一緒に使用する必要があります。
    ```
    unknown, bt601_525, bt601_625, bt709, bt470m, ebu_3213, bt2020, apple, adobe,
    prophoto, cie_1931, dci_p3, display_p3, v_gamut, s_gamut, film_c, aces_ap0, aces_ap1
    ```

- **使用例**
  ```
  例: Dolby VisionからSDRへのトーンマッピング
  --vpp-libplacebo-tonemapping src_csp=dovi,dst_csp=sdr
  ```

### --vpp-libplacebo-tonemapping-lut &lt;string&gt;

  --vpp-libplacebo-tonemapping で使用するlutファイルの指定。


### --vpp-rff
Repeat Field Flagを反映して、フレームを再構築する。rffによる音ズレ問題が解消できる。[--avhw](#--avhw-string), [--avsw](#--avsw-string)使用時のみ有効。

rff=1の場合のみの対応。(rff > 1には対応しない) また、[--trim](#--trim-intintintintintint)とは併用できない。

### --vpp-delogo &lt;string&gt;[,&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;]...
ロゴファイルとロゴ消しのオプションを指定する。ロゴファイルは、".lgd",".ldp",".ldp2"に対応。

- **パラメータ**
  - select=&lt;string&gt;  
    ロゴパックの場合に、使用するロゴを以下のいずれかで指定する。
  
    - ロゴ名
    - インデックス (1,2,...)
    - 自動選択用iniファイル  
      ```
       [LOGO_AUTO_SELECT]
       logo<連番数字>=<マッチパターン>,<リストに表示されているロゴ名(完全一致!)>
      ```
      
      例:
       ```ini
      [LOGO_AUTO_SELECT]
      logo1= (NHK-G).,NHK総合 1440x1080
      logo2= (NHK-E).,NHK-E 1440x1080
      logo3= (MX).,TOKYO MX 1 1440x1080
      logo4= (CTC).,チバテレビ 1440x1080
      logo5= (NTV).,日本テレビ 1440x1080
      logo6= (TBS).,TBS 1440x1088
      logo7= (TX).,TV東京 50th 1440x1080
      logo8= (CX).,フジテレビ 1440x1088
      logo9= (BSP).,NHK BSP v3 1920x1080
      logo10= (BS4).,BS日テレ 1920x1080
      logo11= (BSA).,BS朝日 1920x1080
      logo12= (BS-TBS).,BS-TBS 1920x1080
      logo13= (BSJ).,BS Japan 1920x1080
      logo14= (BS11).,BS11 1920x1080 v3
      ```
  
  - pos=&lt;int&gt;:&lt;int&gt;  
    1/4画素精度のロゴ位置の調整。Aviutlで言うところの &lt;位置 X&gt;:&lt;位置 Y&gt;。
  
  - depth=&lt;int&gt;  
    ロゴの透明度の補正。デフォルト128。Aviutlで言うところの &lt;深度&gt;。
  
  - y=&lt;int&gt;  
  - cb=&lt;int&gt;  
  - cr=&lt;int&gt;  
    ロゴの各色成分の補正。Aviutlで言うところの &lt;Y&gt;, &lt;Cb&gt;, &lt;Cr&gt;。  


### --vpp-afs [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
自動フィールドシフトによるインタレ解除を行う。

- **パラメータ** ... 基本的にはAviutl版のパラメータをそのまま使用する。
  - top=&lt;int&gt;           (上)
  - bottom=&lt;int&gt;        (下)
  - left=&lt;int&gt;          (左)
  - right=&lt;int&gt;         (右)  
    判定に使用する領域から除外する範囲の指定。QSVEEncでは、"左"と"右"は4の倍数である必要がある。
  
  - method_switch=&lt;int&gt; (切替点)  (0-256)  
    切替点が大きいほど、新方式の判定になりやすい(0で常に新方式判定off)
  
  - coeff_shift=&lt;int&gt;   (判定比)  (0-256)  
    判定比率が小さいほど、フィールドをシフトしにくい(0で常にシフト判定off)
  
  - thre_shift=&lt;int&gt;    (縞(シフト))  (0-1024)  
    シフトの判定に使用する縞検出の閾値。値が小さいほど、縞と判定されやすくなる。
  
  - thre_deint=&lt;int&gt;    (縞(解除))  (0-1024)  
    縞解除用の縞検出の閾値。値が小さいほど、縞と判定されやすくなる。
  
  - thre_motion_y=&lt;int&gt; (Y動き) (0-1024)  
  - thre_motion_c=&lt;int&gt; (C動き) (0-1024)  
    動き検出の閾値。値が小さいほど、動きと判定されやすくなる。
  
  - level=&lt;int&gt;         (解除Lv)  
    縞解除の方法の選択。(0 - 4)
  
    | 解除Lv | | |
    |:---|:---|:---|
    | Lv0 | 解除なし | 横縞模様の解除を行わない。<br>フィールドシフトで組み合わされた新しいフレームがそのまま出力になる。|
    | Lv1 | フィールド三重化 | フィールドシフトで組み合わされた新しいフレームに、さらに１つ前の フィールドを残像として足しこむ。<br>動きによる縞模様は完全に残像に変換される。 |
    | Lv2 | 縞検出二重化 | フレーム内で縞模様を検出して、縞の部分を平均化して残像に変える。<br>フィールド単位の動きが少ない映像向け。 |
    | Lv3 | 動き検出二重化 | 前のフレームと比較をして、動き(色の変化)があった部分だけ縞の平均化を行う。 <br>解除Lv2だと平均化されてしまう静止した横縞模様を保存できる。<br>静止したテロップの細かい文字や、アニメなどの枠線付きの静止画の 輪郭をつぶしたくない場合に使用する。| 
    | Lv4 | 動き検出補間 | 前のフレームと比較をして動きがあった部分は、片方のフィールドを潰して残す方のフィールドの画像で補間する。<br>残像はなくなりますが、この解除がかかった部分は縦の解像度が半分になる。 |
    | Lv5 | 斜め線補正補間 | **非対応** |
  
  - shift=&lt;bool&gt;        (フィールドシフト)  
    フィールドシフトを行う。
  
  - drop=&lt;bool&gt;         (間引き)  
    フィールドシフトを行うことで生じた表示時間の1フレームより短いフレームを間引く。これを有効にするとVFR(可変フレームレート)になるので注意。
    QSVEncCでmuxしながら出力する場合には、このタイムコードは自動的に反映される。
    一方、raw出力する場合には、タイムコード反映されないので、vpp-afsのオプションにtimecode=trueを追加してタイムコードを別途出力し、あとからtimecodeファイルを含めてmuxする必要がある。
  
  - smooth=&lt;bool&gt;       (スムージング)  
  - 24fps=&lt;bool&gt;        (24fps化)  
    24fps化を強制する、映画・アニメ用のオプション。フィールドシフトと間引きをonにする必要がある。
  
  - tune=&lt;bool&gt;         (調整モード)  
    縞模様と動きの判定結果の確認用。
  
    | 色 | 意味 |
    |:---:|:---|
    | 青 | 動きを検出 |
    | 灰 | 縞を検出 |
    | 水色 | 動き + 縞を検出 |
  
  - rff=&lt;bool&gt;  
    入力フレームにrffフラグ付きのプログレフレームがある場合、これをチェックしてインタレ解除処理に反映する。rffフラグ付きのプログレフレームについては、フィールドシフトを行わずに、フレームの表示時間の修正のみを行う。
  
  - log=&lt;bool&gt;  
    フレームごとの判定状況等をcsvファイルで出力。(デバッグ用のログ出力)
  
  - timecode=&lt;bool&gt;  
    タイムコードを出力する。
    
- **一括設定用オプション**
  
    たくさんあるパラメータを一括指定するためのオプション。一括設定用オプションは必ず先に読み込まれ、個別オプションの指定があればそちらで上書きされる。
  
  - ini=&lt;string&gt;  
    指定したini設定ファイルから設定を読み込む。この設定ファイルはAviutl版自動フィールドシフト 高速化 7.5a+20以降のafs.aufで出力できるものを使用する。
    
    ```
    [AFS_STG]
    up=8
    bottom=8
    left=16
    right=16
    method_watershed=91
    coeff_shift=191
    thre_shift=447
    thre_deint=44
    thre_Ymotion=111
    thre_Cmotion=222
    mode=4
    field_shift=1
    drop=1
    smooth=1
    force24=1
    tune_mode=0
    log=0
    ```
  
  - preset=&lt;string&gt;
  
    以下の表のプリセットをロードします。
    
    ```
    例: アニメプリセットをロード後、"24fps"をon
    --vpp-afs preset=anime,24fps=true
    ```
    
    |              | default | triple<br>(動き重視) | double<br>(二重化) | anime<br>cinema<br>(アニメ/映画) | min_afterimg<br>(残像最小化) |  24fps<br>(24fps固定)  | 30fps<br>(30fps固定) |
    |:---          |:---:| :---:| :---:|:---:|:---:| :---:| :---:|
    |method_switch |     0   |    0   |     0  |       64        |       0      |    92   |   0   |
    |coeff_shift   |   192   |  192   |   192  |      128        |     192      |   192   |  192  |
    |thre_shift    |   128   |  128   |   128  |      128        |     128      |   448   |  128  |
    |thre_deint    |    48   |   48   |    48  |       48        |      48      |    48   |   48  |
    |thre_motion_y |   112   |  112   |   112  |      112        |     112      |   112   |  112  |
    |thre_motion_c |   224   |  224   |   224  |      224        |     224      |   224   |  224  |
    |level         |     3   |    1   |     2  |        3        |       4      |     3   |    3  |
    |shift         |    on   |  off   |    on  |       on        |      on      |    on   |  off  |
    |drop          |   off   |  off   |    on  |       on        |      on      |    on   |  off  |
    |smooth        |   off   |  off   |    on  |       on        |      on      |    on   |  off  |
    |24fps         |   off   |  off   |   off  |      off        |     off      |    on   |  off  |
    |tune          |   off   |  off   |   off  |      off        |     off      |   off   |  off  |

- **vpp-afs使用上の注意**  
  - Aviutl版とは全く同じ挙動にはなりません。
  - Aviutl版の下記機能には非対応です。
    - 解除Lv5
    - シーンチェンジ検出(解除Lv1)
    - 編集モード
    - ログ保存
    - ログ再生
    - YUY2補間
    - シフト・解除なし

- 使用例
  ```
  例: --vpp-afs preset=24fpsと同じ設定をする例
  --vpp-afs preset=anime,method_switch=92,thre_shift=448,24fps=true
  ```

### --vpp-bwdif [&lt;param1&gt;=&lt;value1&gt;]
bwdifによるインタレ解除を行う。

- **パラメータ**

  - mode

    - frame (default)
      入力と同じフレームレートで出力する。
    - bob
      2倍フレームレートで出力する。

  - order

    - auto (default)
      入力フレームごとのフィールド順を自動判定する。
    - tff
      トップフィールド優先として処理する。
    - bff
      ボトムフィールド優先として処理する。
  - thr=&lt;float&gt;  
    動き判定の閾値。デフォルト 0.0 (0.0 - 100.0)。

### --vpp-yadif [&lt;param1&gt;=&lt;value1&gt;]
yadifによるインタレ解除を行う。

- **パラメータ**

  - mode
  
    - auto (default)  
      維持するフィールドを自動的に選択。
    - tff  
      トップフィールド維持。
    - bff  
      ボトムフィールド維持。
    - bob   
      60fps化を行う(field順は自動選択)。
    - bob_tff   
      60fps化を行う(tff)。
    - bob_bff   
      60fps化を行う(bff)。

### --vpp-nnedi [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
nnediによるインタレ解除を行う。

- **パラメータ**

  - planes=&lt;string&gt;  
    対象plane。`all`、または `y`, `u`, `v` を `:` 区切りで指定。デフォルト: `all`。
  - field=&lt;string&gt;  
    対象フィールド。`bob`, `auto`(デフォルト), `top`, `bottom`, `bob_tff`, `bob_bff`。
  - nsize=&lt;string&gt;  
    NN近傍サイズ。`8x6`, `16x6`, `32x6`, `48x6`, `8x4`, `16x4`, `32x4`(デフォルト)。
  - nns=&lt;int&gt;  
    ニューロン数。`16`, `32`(デフォルト), `64`, `128`, `256`。
  - quality=&lt;string&gt;  
    品質。`fast`(デフォルト) または `slow`。
  - prec=&lt;string&gt;  
    予測ネットワークの演算精度を選択する。
    - `auto`(デフォルト)はXMX版が利用できる場合に`fp16`、それ以外は`fp32`を使用する。
    - `fp32`は従来のFP32演算を使用する。
    - `fp16`はIntel Xe2以降のXMXでFP16入力・FP32累積の積和演算を行う。対応するOpenCLドライバが必要。フィルタ入力が8bitで、`quality=fast`と`quality=slow`の両方ですべての`nsize`と`nns`に対応する。非対応時はエラーになる。FP32と出力に差が生じることがある。
  - prescreen=&lt;int&gt;  
    `2/3/4` をサポート。`0/1` は未対応。デフォルト: `2`。

  - errortype=&lt;string&gt;  
    誤差種別。`abs`(デフォルト) または `square`。
  - clamp=&lt;int&gt;  
    クリップ範囲モード。`0-4`。デフォルト: `1`。
  - double_height=&lt;bool&gt;  
    高さ2倍出力。`field=auto/top/bottom` でのみ有効。デフォルト: `off`。
  - weightfile=&lt;path&gt;  
    `nnedi3_weights.bin` のパス。省略時はWindowsビルドでは `nnedi3_weights.bin` を検索し、Linuxビルドでは組み込みウェイトを使用する。

- **注意**
  - `prescreen=0/1` は未実装。
  - RTGMCで使わない補助パラメータ (実行最適化やデバッグ向け) は現時点では受け付けない。

### --vpp-rtgmc [&lt;param1&gt;=&lt;value1&gt;]
高品質として知られる QTGMC のアルゴリズムを使うインタレ解除フィルタを一部処理をGPU並列向けに緩和したもの。高品質だが処理が重い。

- **主要パラメータ**

  - preset=&lt;string&gt;  
    `slower`, `slow`, `medium`, `fast`, `faster`(デフォルト), `veryfast`, `superfast`, `ultrafast`, `draft`。
    原則としてオリジナルの値を踏襲。
  - tuning=&lt;string&gt;  
    `none`(デフォルト), `dv-sd`, `dv-hd`。

  - preset展開表 (実装値)

    | preset | tr0 | tr1 | tr2 | rep0-thin | rep2-thin | edi | nnsize | nneurons | search_refine | search | searchparam | pelsearch | search_early_sad | chroma_motion | precise | prog_sad_mask |
    |:--|--:|--:|--:|--:|--:|:--|--:|--:|--:|--:|--:|--:|--:|:--|:--|--:|
    | slower | 2 | 2 | 1 | 4 | 4 | nnedi3 | 1 | 1 | 3 | 4 | 2 | 2 | 0 | on | off | 10.0 |
    | slow | 2 | 1 | 1 | 4 | 4 | nnedi3 | 1 | 1 | 3 | 4 | 2 | 2 | 0 | off | off | 10.0 |
    | medium | 2 | 1 | 1 | 3 | 4 | nnedi3 | 5 | 1 | 3 | 4 | 2 | 1 | 8 | off | off | 10.0 |
    | fast | 2 | 1 | 0 | 3 | 4 | nnedi3 | 5 | 0 | 2 | 4 | 2 | 1 | 8 | off | off | 0.0 |
    | faster | 1 | 1 | 0 | 0 | 4 | nnedi3 | 4 | 0 | 2 | 4 | 2 | 1 | 16 | off | off | 0.0 |
    | veryfast | 1 | 1 | 0 | 0 | 4 | nnedi3 | 4 | 0 | 2 | 4 | 1 | 1 | 16 | off | off | 0.0 |
    | superfast | 1 | 1 | 0 | 0 | 3 | nnedi3 | 4 | 0 | 1 | 0 | 1 | 1 | 16 | off | off | 0.0 |
    | ultrafast | 1 | 1 | 0 | 0 | 3 | repyadif | 4 | 0 | 1 | 0 | 1 | 1 | 16 | off | off | 0.0 |
    | draft | 0 | 1 | 0 | 0 | 0 | bob | 4 | 0 | 0 | 0 | 1 | 1 | 16 | off | off | 0.0 |

    - `blksize` は `slower..fast` では `tuning` 依存 (`dv-hd=32`, それ以外=16)、`faster..draft` では固定 `32`。
    - `overlap` は `slower..faster` で `blksize/2`、`veryfast..draft` で `blksize/4`。
    - `subpel` は `slower..slow=2`、`medium..draft=1`。

  - source_match=&lt;int&gt;  
    `0-3`。`match_tr1/match_tr2` は `0-2`、`match_enhance` は `0.0-1.0`。

  - edi/match_edi=&lt;string&gt;  
    `bob`, `yadif`, `cyadif`, `repyadif`, `repcyadif`, `nnedi3`, `passthrough`。
    ただし `source_match>0` 時の `match_edi` は `bob/yadif/cyadif/repyadif/repcyadif/nnedi3` のみ。
  - tr0/rep0-thin/rep0-pad/search_refine
    `tr0=-1..2`、`rep0-thin=0-7`、`rep0-pad=0-3`、`search_refine=0-3`。

  - mv_spatial_refine=&lt;int|auto&gt;  
    モーションベクトルの spatial refine 回数。動きベクトル探索は複数の解像度（解析レベル）を粗→細の順に進む階層構造を取るが、本オプションは各レベルで「**近傍ブロックの動きベクトルを参照してさらに精度を上げる**」spatial refine パスを何回実行するかを指定する。
    デフォルトは `auto` (`-1`) で、**もっとも解像度の低い最上位レベル（ブロック数が最も少ない階層）でのみ spatial refine を行い、それ以降の下位レベルでは行わない**。ブロック数の少ない階層に spatial 情報による精度向上を集中させ、ブロック数の多い下位階層では GPU の並列性を最大限に活用するための既定戦略。
    `0` は spatial refine を全レベルで無効化、`1` は全レベルで1回、`2` は全レベルで2回、以降同様。

  - rep1-thin/rep1-pad/rep2-thin/rep2-pad
    `repN-thin=0-7`、`repN-pad=0-3`。

  - noise系

    ノイズ抽出・平滑化・戻し量を制御する段。主に以下のパラメータで構成される。

    - `noise_process`  
      ノイズ処理段の有効化レベル。`0` は無効、`1` はノイズ処理を有効化、`2` は現状未対応。
    - `denoiser`  
      ノイズ低減器の種類。`nlmeans` は NLMeans 系、`fft3d` は FFT3D 系を使用する。
    - `noise_deint`  
      抽出ノイズの補間方法。`none` は補間なし、`bob` はボブ補間、`generate` はノイズ生成補間(現状未対応)。
    - `sigma`  
      ノイズ推定強度。値を上げるほど平滑化が強くなる。
    - `chroma_noise`  
      色差面もノイズ低減対象に含めるかどうか。
    - `grain_restore` / `noise_restore`  
      平滑化後に粒状感を戻す量。現実装では `noise_process=1` 時のみ有効。
    ただし有効範囲は後述の「注意」を参照。

  - motion系

    モーションベクトル探索と時系列参照の挙動を制御する段。
    - `searchparam` / `pelsearch`  
      探索の広さ・精度側のプリセット係数。`1` は軽量寄り、`2` は精度寄り。
    - `search_early_sad=<int|off>`  
      level0 の予測候補 SAD が指定値未満なら全探索を省略する。値は8x8ブロック・8bit換算で `0-65535`、実際の閾値はblksizeとbit depthに応じて自動スケールされる。`off` (`-1`) で無効。presetの既定値は上表のとおり。
    - `spatial_early_sad=<int|off>`
      level1 探索で得た SAD が指定値未満なら、そのブロックの spatial refine を省略する。値は8x8ブロック・8bit換算で `0-65535`、実際の閾値はblksizeとbit depthに応じて自動スケールされる。デフォルトは `off` (`-1`)。
    - `useflag`  
      参照方向の制限。`0` は前後参照、`1` は過去方向のみ、`2` は未来方向のみ。
    - `pel` / `levels` / `lambda` / `lsad` / `pnew` / `plevel` / `globalmotion`  
      ブロックマッチングの副パラメータ群。探索の粒度・コスト関数・大域動き補正の重みを調整する。
    なお `subpelinterp=2`, `truemotion=false`, `dct=0` は CUDA参照実装互換のため固定。

  - retouch系

    出力の輪郭補正と過剰シャープ抑制を行う後段。
    - `sharpness`  
      基本のシャープ量 (`0.0-1.0`)。大きいほど輪郭強調が強くなる。
    - `limit`  
      旧来互換の抑制係数 (`0.0-1.0`)。高値側でオーバーシュート抑制を強める。
    - `smode`  
      シャープ処理の方式選択 (`0-2`)。`0` は実質オフ、`1/2` は補正経路が異なる。
    - `slmode` / `slrad` / `sovs`  
      シャープ抑制の方式・半径・許容オーバーシュート量 (`slmode=0-4`, `slrad=0-3`, `sovs>=0`)。
    - `svthin`  
      細線化量 (`0.0-1.0`)。インタレ由来の縦方向太りを抑える。
    - `sbb`  
      back-blend の適用モード (`0-3`)。シャープ前後の差分混合位置を制御する。
    - `precise`  
      retouch の精密経路を使うかどうか (`on/off`)。

- **注意**
  - EDI は bob/yadif/cyadif/repyadif/repcyadif/nnedi3(rnnedi3) 相当のみ対応します。NNEDI2/NNEDI/EEDI3(+NNEDI3)/EEDI2/
  TDeint、EdiMaxD、EdiThreads は未対応です。
  - chroma_edi は none または nnedi3(rnnedi3) のみ対応します。
  - ノイズ処理は noise_process=2、ezkeepgrain、denoise_mc=true、noise_tr>0、noise_deint=generate、ShowNoise、
  StabilizeNoise、dfttest/KNLMeansCL、lsb/lsbd/DftDither 相当の経路には対応していません。
  - source_match は 0-3 に対応しますが、MatchPreset/MatchPreset2 による段階別設定、独立した MatchEdi2、EdiMaxD 系の指
  定は未対応です。match_edi は bob/yadif/cyadif/repyadif/repcyadif/nnedi3 の範囲です。
  - FPSDivisor、ShutterBlur、ShutterAngleSrc/Out、SBlurLimit によるモーションブラー/フレーム間引きは未対応です。

### --vpp-rtgmc-bob [&lt;param1&gt;=&lt;value1&gt;]
デバッグ用 `--vpp-rtgmc` bob 単体フィルタ。パラメータ: `order=auto|tff|bff`。

### --vpp-rtgmc-search-prefilter [&lt;param1&gt;=&lt;value1&gt;]
デバッグ用 `--vpp-rtgmc` search reference prefilter 単体フィルタ。パラメータ: `tr0`, `rep0-thin`, `rep0-pad`, `search_refine`, `tv_range`, `chroma_motion`, `dump_y4m`, `dump_stage`, `dump_max_frames`。

### --vpp-rtgmc-edi [&lt;param1&gt;=&lt;value1&gt;]
デバッグ用 `--vpp-rtgmc` EDI 単体フィルタ。パラメータ: `mode`, `nnsize`, `nneurons`, `ediqual`, `chroma_edi`。

### --vpp-rtgmc-retouch [&lt;param1&gt;=&lt;value1&gt;]
デバッグ用 `--vpp-rtgmc` retouch 単体フィルタ。パラメータ: `sharpness`, `limit`, `smode`, `slmode`, `slrad`, `sovs`, `svthin`, `sbb`, `precise`, `tr1`, `tr2`。

### --vpp-rtgmc-shimmer-repair [&lt;param1&gt;=&lt;value1&gt;]
デバッグ用 `--vpp-rtgmc` shimmer repair 単体フィルタ。パラメータ: `stage=rep1|rep2`, `rep-thin`, `rep-pad`, `rep_chroma`。

### --vpp-rtgmc-primitive [&lt;param1&gt;=&lt;value1&gt;]
デバッグ用 `--vpp-rtgmc` primitive/debug 単体フィルタ。パラメータ: `op`, `ref`, `mode`, `weight`, `chroma`。

### --vpp-degrain [&lt;param1&gt;=&lt;value1&gt;]
動き補償つき degrain デバッグフィルタ。

- **パラメータ**
  - preset=&lt;string&gt;  
    surface preset。`custom` (デフォルト), `auto`。原則としてオリジナルの値を踏襲。
  - mode=&lt;string&gt;  
    出力モード。`source` (デフォルト), `analyze`, `compb`, `compf`, `compb2`, `compf2`, `degrain`, `mv`, `sad`。
  - stage=&lt;string&gt;  
    Step2 stage marker。`auto` (デフォルト), `tr1`, `tr2`。
  - tr=&lt;int&gt;  
    Auto preset temporal radius。`1` または `2`。`mode=degrain`, `stage`, `delta` を設定する。
  - blksize/search/overlap/delta/levels/pel  
    ブロックマッチングの形状と時間方向参照半径。
  - thsad/thsadc/thscd1/thscd2  
    degrain とシーンチェンジの閾値。
  - tr0/rep0/search_refine  
    search reference prefilter パラメータ。
  - searchparam/pelsearch/truemotion/lambda/lsad/pnew/plevel/globalmotion/dct/useflag  
    モーション探索の調整パラメータ。
  - search_early_sad=&lt;int|off&gt;  
    level0 の予測候補 SAD が指定値未満なら全探索を省略する。値は8x8ブロック・8bit換算で `0-65535`、実際の閾値はblksizeとbit depthに応じて自動スケールされる。デフォルトは `off` (`-1`)。
  - spatial_early_sad=&lt;int|off&gt;  
    level1 探索で得た SAD が指定値未満なら、そのブロックの spatial refine を省略する。値は8x8ブロック・8bit換算で `0-65535`、実際の閾値はblksizeとbit depthに応じて自動スケールされる。デフォルトは `off` (`-1`)。
  - mv_spatial_refine=&lt;int|auto&gt;  
    モーションベクトルの spatial refine 回数。デフォルトは `auto` (`-1`) で、もっとも解像度の低い最上位レベルでのみ近傍ブロック参照による refine を行い、下位（高解像度）レベルでは行わない。ブロック数の少ない階層に spatial 情報を集中させ、ブロック数の多い下位階層では GPU の並列性を最大限に活用するための既定戦略。`0` は全レベルで無効、`1` は全レベルで1回、`2` は全レベルで2回、以降同様。
  - chroma/binomial/tv_range  
    色差解析、prefilter、レンジ制御。

- **注意**
  - 解析を伴うモードでは levels=2 が必要です。
  - 解析時の blksize は 8/16/32 のみ対応します。
  - overlap は 0 または blksize/2 のみ対応します。
  - delta は 1-5 に対応しますが、delta>2 は analyze または stage=tr2 の degrain のみ対応します。
  - pel は 1/2/4 のみ対応します。

### --vpp-kfm [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
`--vpp-rtgmc`を使用した逆テレシネ・24/30/60混合VFR対応の高品質なインタレ解除フィルタ。重いのでdGPUでの使用を推奨。

- **パラメータ**

  - mode=&lt;string&gt;  
    出力モード。`vfr` (デフォルト), `60`, `24`。
  - preset=&lt;string&gt;  
    RTGMCのpreset。`slower`, `slow`, `medium`, `fast`, `faster`(デフォルト), `veryfast`, `superfast`, `ultrafast`, `draft`。
  - search_early_sad=&lt;int|auto|off&gt;  
    level0 の全探索を省略するSAD閾値。値は8x8ブロック・8bit換算で `0-65535`、実際の閾値はblksizeとbit depthに応じて自動スケールされる。`auto` (デフォルト) はpresetの値、`off` (`-1`) は無効。
  - spatial_early_sad=&lt;int|auto|off&gt;  
    level1 探索で得た SAD が指定値未満なら、そのブロックの spatial refine を省略する。値は8x8ブロック・8bit換算で `0-65535`、実際の閾値はblksizeとbit depthに応じて自動スケールされる。`auto` (デフォルト) はpresetの値 (`slower`/`slow`: 0、`medium`: 16、`fast`: 32、`faster`以降: 64)、`off` (`-1`) は無効。
  - timing=&lt;string&gt;  
    タイミング解析モード。`realtime`, `realtime+` (デフォルト), `strict`。
  - past_cycles=&lt;int&gt;  
    `realtime+` のcommit delay cycle数。デフォルト: 30。

  - thswitch=&lt;float&gt;  
    60p切替threshold。デフォルト: 0.5。
  - ucf=&lt;bool&gt;  
    UCF段を有効化。デフォルト: off。
  - nr=&lt;bool&gt;  
    24p/30pの枝で、UCFの後・patchの前に `vpp-degrain` によるNRを適用する。60pの枝には適用せず、`mode=60` では無効。デフォルト: off。
    NRの `blksize` は入力の高さが720以上なら32、それ未満なら16。`search_early_sad` / `spatial_early_sad` はKFMの設定（プリセット値または明示指定）を引き継ぐ。
    `rff=on` で保持するプログレッシブRFF原画は、UCFとpatchを省略し、24pの枝でNRを適用する。
  - is120=&lt;bool&gt;  
    120fps duration補正用の予約フラグ。デフォルト: on。
  - rff=&lt;bool&gt;  
    プログレッシブRFF入力フレームをインタレ解除せず、そのまま出力する。タイミングの基準には入力timestampを使用する。デフォルト: on。
  - debug=&lt;bool&gt;  
    `timecode` 指定時に `.result.dat` / `.frameinfo.tsv` dumpを出力する。デフォルト: off。

  - debug_stage=&lt;string&gt;  
    `none`, `switch-flag`(`switch-flag-min`), `contains-combe`, `combe-mask`(`combe-mask-min`)。
    24p系デバッグ表示に使用。
  - timecode=&lt;path&gt;  
    timecode v2 dump path。`mode=24/vfr` では `*.duration.txt` も併せて出力する。

### --vpp-decomb [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]  
decombによるインタレ解除を行う。

- **パラメータ**
  
  - full=&lt;bool&gt;  
    すべてのフレームをインタレ解除する。 デフォルト: on。
  - threshold=&lt;int&gt;  
    フレームがインタレ解除が必要か判定する際の閾値。デフォルト 20 (0 - 255)。
  - dthreshold=&lt;int&gt;  
    縞検出の閾値。デフォルト 7 (0 - 255)。
  - blend=&lt;bool&gt;  
    補間の代わりにブレンドする。デフォルト: off。

### --vpp-deinterlace &lt;string&gt;
GPUによるインタレ解除を使用する。"normal", "bob"はわりときれいに解除されるが、"it"はあまりきれいに解除できない。

- **パラメータ**
  - none   ... インタレ解除を行わない
  - normal ... 標準的な60i→30pインタレ解除。
  - bob    ... 60i→60pインタレ解除。
  - it     ... inverse telecine

  また、下記でTFF, BFFを明示的に指定することもできます。

  - normal_tff, normal_bff
  - bob_tff, bob_bff
  - it_tff, it_bff

  互換性のため `auto-bob` も `auto_double` の別名として利用できます。

### --vpp-deint-csp &lt;string&gt;
インタレ解除系フィルタを実行する CSP を指定します。デフォルトは `input` です。

- **パラメータ**
  - input
    インタレ解除系フィルタがある場合、インタレ解除とその前後の密接な処理を入力 CSP 側で実行します。
  - output
    従来動作と同じく、出力 CSP 側でインタレ解除系フィルタを実行します。

### --vpp-ivtc [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
ソフトテレシネ/ハードテレシネ向けの inverse telecine を行います。

- **パラメータ**
  - guide=&lt;int&gt;  (デフォルト: 1)  
    マッチングモード。
    - 0  
      C/P/N の中から match-quality 最小の候補を選択。ただし C が完全に progressive (combing ゼロ) の場合は、別時刻のフィールド混合によるコーミング発生を防ぐため C を維持する。
    - 1  
      C が十分クリーンなら C を優先し、そうでなければ P/N から選択。
  - post=&lt;int&gt;  (デフォルト: 2)  
    フィールドマッチ後に残るコーミングへの後処理。
    - 0  
      後処理なし。
    - 2  
      second-field 行について per-pixel のコーミング判定を行い、combed と検出されたピクセルのみ bob 補間 (上下平均) で置換する。first-field 行は常にそのまま保持される。
  - cycle=&lt;auto|int&gt;  (デフォルト: auto)  
    デシメーション周期。
    - auto  
      入力 fps が ~30fps (28-32fps) の場合のみ `cycle=5` を有効化し、それ以外では無効。
    - 0  
      デシメーション無効。
    - 5  
      3:2 pulldown 想定の 30fps → 24fps デシメーション。
    - 2..16  
      カスタム周期。
  - drop=&lt;int&gt;  (デフォルト: 1)  
    1 サイクルあたりにドロップするフレーム数。現状は `1` のみ対応。
  - combthresh=&lt;float&gt;  (デフォルト: 0.12)  
    画素単位の combing 判定閾値。`0.0 - 1.0`。
  - cleanfrac=&lt;float&gt;  (デフォルト: 0.01)  
    `guide=1` と `post=2` で使用するブロック単位の clean 判定閾値。1ブロック内で combed と判定されるピクセルの許容割合を指定する。
  - nt=&lt;int&gt;  (デフォルト: 10)  
    マッチ評価におけるノイズ許容値（8bit基準）。
  - cthresh=&lt;int&gt;  (デフォルト: 4)  
    マッチ評価における画素単位の縞検出閾値（8bit基準）。
  - combpel=&lt;int&gt;  (デフォルト: 8)  
    ブロックを縞ありと判定するために必要な縞画素数。
  - scthresh=&lt;float&gt;  (デフォルト: 0.0)  
    最大SADに対するシーンチェンジ判定閾値。`0.0` の場合は適応閾値を使用する。
  - mixed=&lt;bool&gt;  (デフォルト: off)  
    RFF/progressive区間と本物のインタレース区間が混在するTS向けの混合モード。`--avsw` または `--avhw` 入力が必要。
    RFF区間はdecimateせず、repeat field pendingがある場合のみcopy候補とfield再構築候補を比較し、縞が少ない候補を24000/1001fpsのCFRでdirect emitする。
    インタレース区間は通常のfield match / post processを行い、内部で `cycle=5,drop=1` により30fps→24fps化する。
    `mixed=on` は `expand=on` およびユーザー指定の `cycle` と併用不可。

  - tff=&lt;auto|on|off&gt;  (デフォルト: auto)  
    フィールド順。`auto` では各入力フレームの `picstruct` を参照し、不明時は入力設定を既定値として使う。
  - log=&lt;path|bool&gt;  
    フレームごとのマッチ結果ログを出力する。`log=true` の場合は出力ファイル名を元に `*.ivtc.log.txt` を生成する。

### --vpp-decimate [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]  
重複フレームを削除します。

- **パラメータ**
  - cycle=&lt;int&gt;  (デフォルト: 5)  
    ドロップするフレームの周期。ここで設定したフレーム数の中から指定フレーム数をドロップする。
  - drop=&lt;int&gt;  (デフォルト: 1)  
    cycle内にドロップするフレーム数。ここで設定したフレーム数の中から1枚フレームをドロップする。
  
  - thredup=&lt;float&gt;  (デフォルト: 1.1,  0.0 - 100.0)  
    重複と判定する閾値。
  
  - thresc=&lt;float&gt;   (デフォルト: 15.0,  0.0 - 100.0)  
    シーンチェンジと判定する閾値。
  
  - blockx=&lt;int&gt;  
  - blocky=&lt;int&gt;  
    重複判定の計算を行うブロックサイズ。デフォルト: 32。 
    ブロックサイズは 4, 8, 16, 32, 64のいずれかから選択可能。
    
  - chroma=&lt;bool&gt;  
    色差成分を考慮した判定を行う。(デフォルト: on)
    
  - log=&lt;bool&gt;  
    判定結果のログファイルの出力。 (デフォルト: off)
    

### --vpp-mpdecimate [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]  
連続した重複フレームを削除し、VFR動画を作ることで、実効的なエンコード速度の向上と圧縮率向上を測ります。
なお、このフィルタを使用すると[--avsync](./QSVEncC_Options.ja.md#--avsync-string) vfrが自動で有効になります。

- **パラメータ**
  - hi=&lt;int&gt;  (デフォルト: 768)  
    ドロップ対象とするかどうかの閾値。各8x8ブロックの中の差分の総和が、ひとつでもこの閾値を上回っていれば、ドロップ対象から外す。
  
  - lo=&lt;int&gt;  (デフォルト: 320)  
  - frac=&lt;float&gt;  (デフォルト: 0.33)  
    ドロップ対象とするかどうかの閾値。各8x8ブロックの中の差分の総和について、閾値"lo"を上回っているブロックの数をカウントし、
    それが全体のブロック数に占める割合が"frac"以上であればドロップ対象から外す。
  
  - max=&lt;int&gt;  (デフォルト: 0)  
    正の値での指定: 連続ドロップフレーム数の上限。  
    負の値での指定: 間引く1フレームを決めるフレーム間隔の下限。
  - keep=&lt;int&gt;  (デフォルト: 0)  
    連続する類似フレームを何枚保持してから破棄を開始するか。
    
  - log=&lt;bool&gt;  
    判定結果のログファイルの出力。 (デフォルト: off)

### --vpp-convolution3d [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
3次元ノイズ除去フィルタ。

- **パラメータ**
  - matrix=&lt;string&gt;  (デフォルト=original)  
    使用するmatrixの選択。  
    - standard
      ```
      1 2 1 2 4 2 1 2 1 
      2 4 1 4 8 4 2 4 1 
      1 2 1 2 4 2 1 2 1 
      ```
    - simple
      ```
      1 1 1 1 1 1 1 1 1 
      1 1 1 1 1 1 1 1 1 
      1 1 1 1 1 1 1 1 1 
      ```
  
  - fast=&lt;bool&gt  (default=false)  
    計算を簡略化した高速モードを使用する。
  
  - ythresh=&lt;float&gt;  (デフォルト=3, 0-255)  
    空間方向の輝度成分の閾値で、輪郭の保護を行う。値を大きくするとノイズ除去が強くなるものの、輪郭がぼけてしまう可能性が高まる。
  
  - cthresh=&lt;float&gt;  (デフォルト=4, 0-255)  
    空間方向の色差成分の閾値で、輪郭の保護を行う。値を大きくするとノイズ除去が強くなるものの、輪郭がぼけてしまう可能性が高まる。
  
  - t_ythresh=&lt;float&gt;  (デフォルト=3, 0-255)  
    時間方向の輝度成分の閾値で、シーンチェンジでの残像を防止する。値を大きくするとノイズ除去が強くなるものの、シーンチェンジで残像が生じやすくなる。10以下の値が推奨。
  
  - t_cthresh=&lt;float&gt;  (デフォルト=4, 0-255)  
    時間方向の色差成分の閾値で、シーンチェンジでの残像を防止する。値を大きくするとノイズ除去が強くなるものの、シーンチェンジで残像が生じやすくなる。10以下の値が推奨。

- 使用例
  ```
  例: simple matrixの使用
  --vpp-convolution3d matrix=simple
  ```

### --vpp-smooth [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]

- **パラメータ**
  - quality=&lt;int&gt;  (default=3, 1-6)  
    処理の品質。値が大きいほど高精度だが遅くなる。
  
  - qp=&lt;int&gt;  (default=12, 1 - 63)  
    フィルタの強さ。値が大きいほど強さが増すが、輪郭がぼける等の副作用も強くなる。
    
  - prec (デフォルト: auto)  
    演算精度の選択。
    - auto  
      可能な場合、fp16を用いて高速化を図る。それ以外の場合はfp32を用いる。
    
    - fp32  
      単精度浮動小数点を使って計算する。
    
    - fp16  
      半精度浮動小数点をメインに使って計算する。


### --vpp-denoise-dct [&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;],...

  もう一つのDCTベースのノイズ除去フィルタ。

- **パラメータ**
  - step=&lt;int&gt;  
    処理の品質。値が小さいほど高精度だが遅くなる。  
    - 1 (high quality, slow)
    - 2 (default)
    - 4
    - 8 (fast)
  
  - sigma=&lt;float&gt;  (default=4.0)  
    フィルタの強さ。値が大きいほど強さが増すが、輪郭がぼける等の副作用も強くなる。
    
  - block_size=&lt;int&gt;  (default=8)  
    - 8
    - 16 (slow)

### --vpp-fft3d [&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;],...

  FFTベースのノイズ除去フィルタ。

- **パラメータ**
  - sigma=&lt;float&gt;  
    フィルタ強度。 (default=1.0, 0.0 - 100.0)
  - sigma2=&lt;float&gt; / sigma3=&lt;float&gt; / sigma4=&lt;float&gt;  
    中高周波数 / 中低周波数 / 低周波数側のフィルタ強度。0.0 の場合は sigma と同じ値を使用。(default=0.0, 0.0 - 100.0)
  
  - amount=&lt;float&gt;  (default=1.0, 0.0 - 1.0)  
    ノイズ除去量。
    
  - block_size=&lt;int&gt;  (default=32)  
    FFTの計算ブロックサイズ。
    - 8
    - 16
    - 32
    - 64

  - overlap=&lt;float&gt;  (default=0.5, 0.2 - 0.8)  
    FFTブロック同士のオーバーラップサイズ。アーティファクト発生を防ぐため、0.5以上が推奨。
  
  - method=&lt;int&gt; (default = 0)
    - 0 ... wiener法
    - 1 ... 閾値による打ち切り

  - temporal=&lt;int&gt; (default = 1)
    - 0 ... 空間方向のフィルタリングのみ
    - 1 ... 時間方向のフィルタリングも行う

  - bt=&lt;int&gt; (default = 0)
    - 0 ... temporal の指定に従う
    - 1 ... 空間方向のみ
    - 2 ... 前フレーム + 現在フレーム
    - 3 ... 前フレーム + 現在フレーム + 次フレーム
    - 4 ... 2つ前のフレーム + 前フレーム + 現在フレーム + 次フレーム
    - -1 ... sharpen/degrid のみ

  - sharpen=&lt;float&gt;  
    周波数領域でのシャープ化強度。0.0 で無効。(default=0.0, -10.0 - 10.0)
  - scutoff=&lt;float&gt;  
    シャープ化のカットオフ周波数。(default=0.30, 0.0 - 1.0)
  - svr=&lt;float&gt;  
    シャープ化の垂直方向比率。0.0 で垂直方向を無効化。(default=1.00, 0.0 - 10.0)
  - smin=&lt;float&gt; / smax=&lt;float&gt;  
    シャープ化の最小/最大制限。(default=10.0/100.0)
  - degrid=&lt;float&gt;  
    ブロック格子補正の強度。0.0 で無効、1.0 で標準補正。(default=0.0, 0.0 - 2.0)
  - signorm=&lt;bool&gt;  
    sigma/smin/smax を実ノイズパワー単位として扱う。false では従来互換の scale を使用。(default=false)
  - prec=&lt;string&gt; (default = auto)
    - auto ... 可能な場合fp16(半精度浮動小数点)で計算する (高速)
    - fp32 ... 常にfp32(単精度浮動小数点)で計算する
    

### --vpp-msmooth [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
ディテール保持型スムージングフィルタ。エッジを検出してマスクを作成し、エッジ以外の領域に対して反復的な平滑化を行う。

- **パラメータ**
  - strength=&lt;int&gt; (default=3, 0 - 20)  
    スムージングの反復回数。値が大きいほど強い平滑化効果。
  
  - threshold=&lt;float&gt;  (default=15.0, 0.0 - 255.0)  
    エッジ検出の閾値。
  - threshold_c=&lt;float&gt;  (default=-1.0, -1.0 / 0.0 - 255.0)  
    色差成分のエッジ検出の閾値。-1.0 の場合は threshold と同じ値を使用。
  
  - highq=&lt;bool&gt;  (default=true)  
    trueの場合、4方向(対角+水平垂直)でエッジ検出を行う。falseの場合は対角2方向のみ。
  
  - mask=&lt;bool&gt;  (default=false)  
    trueの場合、スムージングの代わりにエッジマスクを出力する(デバッグ用)。

- 使用例
  ```
  例: デフォルト設定
  --vpp-msmooth
  
  例: 強めの平滑化
  --vpp-msmooth strength=6,threshold=10.0,threshold_c=18.0
  ```

### --vpp-knn [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]

- **パラメータ**
  - radius=&lt;int&gt;  (default=3, 1-5)  
    適用半径。値が大きいほど効果が強くなる一方、処理が重くなる。
  - d=&lt;int&gt;  (default=0, 0 - 2)  
    時間方向半径。前後フレームを重み計算に含める。
  
  - strength=&lt;float&gt;  (default=0.08, 0.0 - 1.0)  
    フィルタの強さ。値が大きいほど効果が強くなる。
  
  - lerp=&lt;float&gt;  (default=0.2, 0.0 - 1.0)  
    ノイズ除去ピクセルへのオリジナルピクセルのブレンド度合い。
  
  - th_lerp=&lt;float&gt;   (default=0.8, 0.0 - 1.0)  
    エッジ検出の閾値。
  
- 使用例
  ```
  例: すこし強め
  --vpp-knn radius=3,strength=0.10,lerp=0.1
  ```

### --vpp-nlmeans [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
Non local meansを用いたノイズ除去フィルタ。

- **パラメータ**
  - sigma=&lt;float&gt;  (default=0.005, 0.0 -)  
    ノイズの分散。 より大きな値にするとより強くノイズ除去を行う。
  
  - h=&lt;float&gt;  (default=0.05, 0.0 <)  
    パラメータ。 値を大きくすると重みがより均一になる。
  
  - patch=&lt;int&gt;  (default=5, 3 - )  
    パッチのサイズ。奇数で指定。
  
  - search=&lt;int&gt;  (default=11, 3 - )  
    探索範囲。奇数で指定。 
  - d=&lt;int&gt;  (default=0, 0 - 5)  
    時間方向の参照半径。`0` では従来の空間方向のみのNLMeansを使用する。
  - search_t=&lt;int&gt;  (default=11, 3 - )  
    時間方向参照フレームでの探索範囲。奇数で指定。
  
  - fp16=&lt;string&gt;  (default=blockdiff)  
    - none  
      fp16を使用せず、fp32を使用する。高精度だが遅い。

    - blockdiff  
      ブロックの差分計算にのみfp16を使用する。精度と速度のバランスが良い。

    - all  
      重みの計算にもfp16を使用する。高速だが低精度。
  
- 使用例
  ```
  例: 探索範囲を広げてより高精度に
  --vpp-nlmeans patch=7,search=15

  例: 時間方向のNLMeansを有効化
  --vpp-nlmeans d=1,search_t=7
  ```

### --vpp-bm3d [&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;],...
ブロックマッチングと3次元協調フィルタリングによるBM3Dノイズ除去。ハードしきい値による基本推定の後、Wienerフィルタで最終推定を行う。内部形式が8bitまたは16bitのplanar YUVに対応する。

- **パラメータ**
  - profile=&lt;string&gt; (default=fast)
    `block_step`、`group_size`、`bm_range`をまとめて設定する。`fast`、`lc`、`np`、`high`から選択する。`profile`より後に書いた個別パラメータを優先する。
  - sigma=&lt;float&gt; (default=3.0, 0 または 0.5-100)  
    8bit換算のノイズ標準偏差。`0`ではbit完全一致のコピーとなる。
  - block_step=&lt;int&gt; (default=8, 1-8)  
    参照パッチ間の間隔。ブロックサイズ自体は8固定。
  - group_size=&lt;int&gt; (default=8, 1-32)  
    1グループに含める類似ブロックの最大数。時間方向処理では16まで。
  - bm_range=&lt;int&gt; (default=9, 1-32)  
    ブロックマッチングの探索半径。
  - radius=&lt;int&gt; (default=0, 0-4)  
    時間方向の履歴半径。`0`では空間方向のみ処理する。先頭から利用可能な履歴を使うため、最初の`radius`フレームも空間版へ戻さず、蓄積済みの履歴だけで時間方向処理する。
  - chroma=&lt;bool&gt; (default=false)  
    色差プレーンもノイズ除去する。
### --vpp-pmd [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
正則化pmd法によるノイズ除去。弱めのノイズ除去を行いたいときに使用する。

- **パラメータ**
  - apply_count=&lt;int&gt;  (default=2, 1- )  
    適用回数。繰り返し適用することで、より強くノイズが除去されます。デフォルトは2。
  
  - strength=&lt;float&gt;  (default=100, 0-100)  
    1回ごとのフィルタの強さ。
  
  - threshold=&lt;float&gt;  (default=100, 0-255)  
    フィルタの輪郭検出の閾値。小さいほど輪郭を保持するようになるが、フィルタの効果も弱まる。
  - useexp=&lt;bool&gt;  (default=true)  
    係数計算にexp関数を使用する。falseにすると簡易式を使用する。

- 使用例
  ```
  例: すこし弱め
  --vpp-pmd apply_count=2,strength=90,threshold=120
  ```

### --vpp-hqdn3d [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
HQDN3D による空間・時間方向のノイズ除去を行う。`cl_khr_fp16` 対応デバイスでは中間バッファに FP16 を自動使用し、非対応デバイスでは FP32 にフォールバックする。

- **パラメータ**
  - luma_spatial=&lt;float&gt;  (default=4.0, 0-255)  
    輝度の空間方向ノイズ除去の強さ。
  
  - chroma_spatial=&lt;float&gt;  (default=3.0, 0-255)  
    色差の空間方向ノイズ除去の強さ。
  
  - luma_temporal=&lt;float&gt;  (default=6.0, 0-255)  
    輝度の時間方向ノイズ除去の強さ。
  
  - chroma_temporal=&lt;float&gt;  (default=4.5, 0-255)  
    色差の時間方向ノイズ除去の強さ。
  
- 使用例
  ```
  --vpp-hqdn3d luma_spatial=4.0,chroma_spatial=3.0,luma_temporal=6.0,chroma_temporal=4.5
  ```

### --vpp-denoise &lt;int&gt; or [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
GPUによるノイズ除去を行う。0 - 100 の間でノイズ除去の強さを指定する。短縮系では強度のみの設定。
modeを省略した場合はlegacyモードを使用する。

- **パラメータ**
  - mode=&lt;string&gt;  
    - legacy (デフォルト)
      従来のノイズ除去実装を使用する。`mode=legacy`で明示的に指定することもできる。

    - auto
      自動的に適切なモードを選択する。
  
    - auto_bdrate  
      エンコード用にBD rate改善を目指したノイズ除去を行い、その強度は自動で決定する。
      
    - auto_subjective  
      エンコード用に主観品質改善を目指したノイズ除去を行い、その強度は自動で決定する。
  
    - auto_adjust  
      動画再生用に主観品質改善を目指したノイズ除去を行い、その強度は自動で決定する。
  
    - pre  
      エンコード用のノイズ除去を設定された強度で行う。
  
    - post  
      動画再生用のノイズ除去を設定された強度で行う。
  
  - strength=&lt;int&gt;  
    0 - 100 の間でノイズ除去の強さを指定する。modeがauto_bdrate, auto_subjective, auto_adjustの場合には強度は自動で決定されるため無効。

- **使用例**
  ```
  --vpp-denoise strength=5
  --vpp-denoise mode=legacy,strength=5
  ```
  いずれもlegacyモードを使用する。

### --vpp-image-stab &lt;string&gt;
image stabilizerのモードの指定。

- **パラメータ**
  - none
  - upscale
  - box

### --vpp-mctf [ "auto" or &lt;int&gt; ]
動き補償付き時間軸ノイズ除去を行う。引数を省略した場合、あるいは"auto"を指定した場合は、
自動的にノイズ除去の強さが調整される。また、1(弱) - 20(強) の間でノイズ除去の強さを指定することもできる。

### --vpp-subburn [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
指定した字幕の焼きこみを行う。テキスト形式の字幕については、[libass](https://github.com/libass/libass)を用いたレンダリングを行う。

- **パラメータ**
  - track=&lt;int&gt;  
    入力ファイルの指定した字幕トラックを焼きこむ。(--avhw, --avsw時のみ有効、字幕トラックは1,2,3,...で指定)
    
  - filename=&lt;string&gt;  
    指定したファイルの字幕トラックを焼きこむ。
  
  - charcode=&lt;string&gt;  
    字幕の文字コードの指定。(字幕がtext形式の場合)
  
  - shaping=&lt;string&gt;  
    字幕のレンダリングの品質の指定。(字幕がtext形式の場合)
    - simple
    - complex (デフォルト)
  
  - scale=&lt;float&gt; (デフォルト=0.0 (auto))  
    bitmap形式の字幕の表示サイズの倍率  
  
  - transparency=&lt;float&gt; (デフォルト=0.0, 0.0 - 1.0)  
    字幕に透過性を追加する。  
  
  - brightness=&lt;float&gt; (デフォルト=0.0, -1.0 - 1.0)  
    字幕の輝度の調整を行う。  
  
  - contrast=&lt;float&gt; (デフォルト=1.0, -2.0 - 2.0)  
    字幕のコントラストの調整を行う。  
    
  - vid_ts_offset=&lt;bool&gt;  
    動画ファイルの最初のタイムスタンプに合わせて、タイムスタンプを補正する。 (デフォルト=on)
    なお、"track"を使用する場合は、このオプションは常にオンになります。
  
  - ts_offset=&lt;float&gt; (デフォルト=0.0)  
    字幕のtimestampを秒単位で調整(デバッグ用)  
  
  - fontsdir=&lt;string&gt;  
    字幕で使用するフォントの存在するフォルダの指定。
  
  - forced_subs_only=&lt;bool&gt;  
    forced flagのついた字幕のみを焼きこむ。 (デフォルト=off)

- 使用例
  ```
  例1: 入力ファイルの字幕トラックを焼きこみ
  --vpp-subburn track=1
  
  例2: PGS字幕をファイルから焼きこみ
  --vpp-subburn filename="subtitle.sup"
  
  例3: Shift-JISな文字コードのassファイルの焼きこみ
  --vpp-subburn filename="subtitle.sjis.ass",charcode=sjis,shaping=complex
  ```

### --vpp-libplacebo-shader [&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;],...

[libplacebo](https://code.videolan.org/videolan/libplacebo)を使用して指定されたパスのカスタムシェーダーを適用します。Windowsでのみ対応しています。

- **パラメータ**
    - shader=&lt;string&gt;  
      対象のshaderファイルのパス。(glslファイル)
    - &lt;name&gt;=&lt;value&gt;  
      シェーダーを解析する前に、シェーダー内の `#define &lt;name&gt; ...` の値を置換します。シェーダーソースに対するコンパイル時パラメータで、複数指定できます。`custom=` で指定するパラメータとは別のものです。
    - custom=&lt;name&gt;=&lt;value&gt;  
      シェーダー内の `//!PARAM` で宣言された実行時パラメータを設定します。libplaceboによって型と範囲が検証されます。複数指定できます。
    - res=&lt;int&gt;x&lt;int&gt;  
      フィルタの出力解像度。
    - csp=&lt;string&gt;  
      libplaceboに渡す入力CSPを指定。
      yuv444 (デフォルト) では従来通り4:4:4へ変換してから処理し、
      yuv420 では4:2:0入力時のアップサンプリングをスキップしてlibplacebo側でクロマ処理を行う。
      ```
      yuv444, yuv420
      ```

    - colorsystem=&lt;string&gt;  
      使用する色空間を指定。デフォルトでは入力ファイルから自動的に設定される。
      ```
      unknown, bt601, bt709, smpte240m, bt2020nc, bt2020c, bt2100pq, bt2100hlg, dolbyvision, ycgco, rgb, xyz, ycgco-re, ycgco-ro
      ```

    - transfer=&lt;string&gt;  
      出力のトランスファ関数を指定。デフォルトでは入力ファイルから自動的に設定される。
      ```
      unknown, srgb, bt1886, linear,
      gamma18, gamma20, gamma22, gamma24, gamma26, gamma28,
      prophoto, st428, pq, hlg, vlog, slog1, slog2
      ```

    - resampler=&lt;string&gt;  
      リサンプルが必要な場合に使用するフィルタ関数を指定。デフォルトは libplacebo-ewa-lanczos 。
      ```
      libplacebo-spline16, libplacebo-spline36, libplacebo-spline64, libplacebo-nearest,
      libplacebo-bilinear, libplacebo-gaussian, libplacebo-sinc, libplacebo-lanczos, 
      libplacebo-ginseng, libplacebo-ewa-jinc, libplacebo-ewa-lanczos, 
      libplacebo-ewa-lanczossharp, libplacebo-ewa-lanczos4sharpest, 
      libplacebo-ewa-ginseng, libplacebo-ewa-hann, libplacebo-ewa-hanning, 
      libplacebo-bicubic, libplacebo-triangle, libplacebo-hermite, libplacebo-catmull-rom, 
      libplacebo-mitchell, libplacebo-mitchell-clamp, libplacebo-robidoux, 
      libplacebo-robidouxsharp, libplacebo-ewa-robidoux, libplacebo-ewa-robidouxsharp
      ```

    - radius=&lt;float&gt;  
      拡大縮小アルゴリズムの半径。vpp-resizeの表で "resizable" にチェックが入っているもののみ有効。 (0.0 - 16.0、デフォルト = 自動)
    - clamp=&lt;float&gt;  
      負の重みに対するクランプ係数。1.0にすると負の重みが0になります。(0.0 -   1.    0、デフォルト = 0.0)
    - taper=&lt;float&gt;  
     重み関数の中心部分を平坦化します。(0.0 - 1.0、デフォルト = 0.0)
    - blur=&lt;float&gt;  
      追加のぼかし係数。(0.0 - 100.0、デフォルト = 0.0)
    - antiring=&lt;float&gt;  
      アンチリンギング強度。(0.0 - 1.0、デフォルト = 0.0)
    
    - linear=&lt;bool&gt;  
      処理前に画像を線形化してスケーリングを行います。(デフォルト = false)
    - sigmoid=&lt;bool&gt;  
      スケーリング時に sigmoidization を有効化します。(デフォルト = false)
      `linear=true` が必要で、主にアップスケーリング経路で有効です。

    - sigmoid_center=&lt;float&gt;  
      sigmoid の中心値を指定します。(0.0 - 1.0)
      未指定時は libplacebo の既定値 (0.75) を使用します。
    - sigmoid_slope=&lt;float&gt;  
      sigmoid の傾きを指定します。(1.0 - 20.0)
      未指定時は libplacebo の既定値 (6.5) を使用します。


- 使用例
    ``` 
    例: カスタムシェーダを使用した 1280x720 -> 2560x1440 へのリサイズ。
    --vpp-libplacebo-shader shader=default-shader-pack-2.1.0\Anime4K_Upscale_CNN_x2_L.glsl,res=2560x1440

    例: シェーダーの //!PARAM を設定。
    --vpp-libplacebo-shader shader=example.glsl,custom=GAIN=1.5

    例: シェーダーの #define を設定。
    --vpp-libplacebo-shader shader=example.glsl,GAIN=1.5
    ```

### --vpp-descale [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
既知のアップスケールカーネルを逆算し、元の低解像度に近い画像へ縮小します。

- **パラメータ**
    - kernel=&lt;string&gt;  
      逆算するアップスケールカーネル。デフォルトは bicubic。
      ```
      bilinear, bicubic, spline16, spline36, spline64, lanczos2, lanczos3, lanczos4, auto
      ```

    - width=&lt;int&gt; / height=&lt;int&gt;  
      出力する元解像度。明示カーネルでは両方を指定します。
    - b=&lt;float&gt;, c=&lt;float&gt;  
      bicubic のパラメータ。デフォルトは b=0.0, c=0.5。
    - src_left=&lt;float&gt;, src_top=&lt;float&gt;  
      入力画像のサブピクセルオフセット。デフォルトは 0.0。
    - src_width=&lt;float&gt;, src_height=&lt;float&gt;  
      非整数のネイティブサイズを持つソース向けの有効ソース幅/高さ。デフォルト: 0.0 (無効)。
    - border_handling=&lt;string&gt;  
      端処理。デフォルトは mirror。
      ```
      mirror, zero, repeat
      ```

    - auto=&lt;bool&gt;
      `kernel=auto` と解像度探索を有効にします。入力を別途開いて `detect_frames` 枚を解析するため、stdin や pipe では使用できません。

    - search_min=&lt;int&gt;, search_max=&lt;int&gt;, search_step=&lt;int&gt;
      `auto=true` 時の探索範囲と細かさ。`search_step` のデフォルトは 1。

    - detect_frames=&lt;int&gt;  
      自動検出で平均化するフレーム数。デフォルトは 10。
    - show_scores=&lt;bool&gt;  
      自動検出時の候補スコアをログに出力します。デフォルトは false。

- 使用例
    ```
    --vpp-descale kernel=bicubic,width=1280,height=720,b=0,c=0.5
    --vpp-descale auto=true,detect_frames=8
    ```


### --vpp-resize &lt;string&gt;
リサイズのアルゴリズムを指定する。

- **オプション**
  - algo=&lt;string&gt;  
    デフォルトは "auto" で自動的に適切なものを選択する。

    - VPLの高速hwリサイズフィルタ

      | 名前 | 説明 |
      |:---|:---|
      | simple   | Nearest Neighbor法による高速なリサイズ |
      | advanced | 高品質なリサイズ |
      | mfx_ai_superres | AIベースのスーパーレゾリューション |

      - 追加パラメータ

        - superres-mode=&lt;string&gt;  
          - disabled
          - default
          - sharpen
          - artifactremoval

        - superres-algo=&lt;string&gt;  
          superresのアルゴリズム
          
          - default
          - 1 ... 標準品質
          - 2 ... 高品質

    - OpenCLで実装したリサイズフィルタ
  
      | 名前 | 説明 |
      |:---|:---|
      | bilinear      | 線形補間                                   |
      | bicubic       | 双3次補間                                  |
      | spline16      | 4x4 Spline補間                             |
      | spline36      | 6x6 Spline補間                             |
      | spline64      | 8x8 Spline補間                             |
      | lanczos2      | 4x4 lanczos補間                            |
      | lanczos3      | 6x6 lanczos補間                            |
      | lanczos4      | 8x8 lanczos補間                            |
      | gauss         | ガウス補間 (p=2.0)                         |
      | fsr1          | AMD FidelityFX Super Resolution 1.0 (EASU + RCAS) |

      - fsr1 の追加パラメータ

        - sharpness=&lt;float&gt;  
          RCASのシャープネス。(0.0 - 1.0、デフォルト = 0.5)

    - [libplacebo](https://code.videolan.org/videolan/libplacebo)ライブラリのリサイズフィルタ
    
      | 名前 | 説明 | resizable |
      |:---|:---|:---:|
      | libplacebo-spline16      | 4x4 Spline補間                       | |
      | libplacebo-spline36      | 6x6 Spline補間                       | |
      | libplacebo-spline64      | 8x8 Spline補間                       | |
      | libplacebo-nearest       | 最近傍点選択                         | |
      | libplacebo-bilinear      | 線形補間                             | &check; |
      | libplacebo-gaussian      | ガウス補間                           | &check; |
      | libplacebo-sinc          | Sinc補間                             | &check; |
      | libplacebo-lanczos       | Lanczos補間                          | &check; |
      | libplacebo-ginseng       | Ginseng補間                          | &check; |
      | libplacebo-ewa-jinc      | EWA Jinc補間                         | &check; |
      | libplacebo-ewa-lanczos   | EWA Lanczos補間                      | &check; |
      | libplacebo-ewa-lanczossharp | EWA Lanczos Sharp補間             | &check; |
      | libplacebo-ewa-lanczos4sharpest | EWA Lanczos 4 Sharpest補間    | &check; |
      | libplacebo-ewa-ginseng  | EWA Ginseng補間                       | &check; |
      | libplacebo-ewa-hann     | EWA Hann補間                          | &check; |
      | libplacebo-ewa-hanning  | EWA Hanning補間                       | &check; |
      | libplacebo-bicubic      | 双3次補間                             | |
      | libplacebo-triangle     | 三角補間                              | |
      | libplacebo-hermite      | Hermite補間                           | |
      | libplacebo-catmull-rom  | Catmull-Rom補間                       | |
      | libplacebo-mitchell     | Mitchell補間                          | |
      | libplacebo-mitchell-clamp | Mitchell Clamp補間                  | |
      | libplacebo-robidoux     | Robidoux補間                          | |
      | libplacebo-robidouxsharp | Robidoux Sharp補間                   | |
      | libplacebo-ewa-robidoux | EWA Robidoux補間                      | |
      | libplacebo-ewa-robidouxsharp | EWA Robidoux Sharp補間           | |
    
      Windowsのx64版のみ対応です。

      - 追加パラメータ

        - pl-radius=&lt;float&gt;  
          libplacebo-resampleで使用される拡大縮小アルゴリズムの半径。表で "resizable" にチェックが入っているもののみ有効。 (0.0 - 16.0、デフォルト = 自動)
      
        - pl-clamp=&lt;float&gt;  
          libplacebo-resampleで使用される負の重みに対するクランプ係数。1.0にすると負の重みが0になります。(0.0 -   1.    0、デフォルト = 0.0)
      
        - pl-taper=&lt;float&gt;  
          libplacebo-resampleの重み関数の中心部分を平坦化します。(0.0 - 1.0、デフォルト = 0.0)
      
        - pl-blur=&lt;float&gt;  
          libplacebo-resampleの追加のぼかし係数。(0.0 - 100.0、デフォルト = 0.0)
      
        - pl-antiring=&lt;float&gt;  
          libplacebo-resampleのアンチリンギング強度。(0.0 - 1.0、デフォルト = 0.0)

- **使用例**
  ```
  例: spline64を使用する (短縮表記)
  --vpp-resize spline64

  例: spline64を使用する
  --vpp-resize algo=spline64

  例: libplaceboのリサイズフィルタを使用する
  --vpp-resize algo=libplacebo-sinc,pl-radius=3.0,pl-antiring=0.5
  
  例: mfx_ai_superresを使用する
  --vpp-resize algo=mfx_ai_superres,superres-mode=sharpen,superres-algo=2

  例: fsr1を使用する
  --vpp-resize algo=fsr1,sharpness=0.8
  ```

### --vpp-resize-mode &lt;string&gt;
リサイザのモードを指定する。

- **パラメータ**
  | オプション名 | 説明 |
  |:---|:---|
  | auto  | 自動的に適切なものを選択 |
  | lowpower | HWによる省電力なリサイズ |
  | quality | 高品質なリサイズ |

### --vpp-unsharp [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
unsharpフィルタ。輪郭・ディテール強調用のフィルタ。

- **パラメータ**
  - radius=&lt;int&gt; (default=3, 1-9)  
    輪郭・ディテール検出の範囲。より大きな値とすることで、より広い範囲のディテールに反応して強調をかけるようになる。
  
  - weight=&lt;float&gt; (default=0.5, 0-10)  
    輪郭・ディテール強調の強さ。より大きな値とすることで、強く強調がかかる。
  
  - threshold=&lt;float&gt;  (default=10.0, 0-255)  
    輪郭・ディテール検出の閾値。閾値以上の差異がある画素に対して、輪郭強調を行う。

- 使用例
  ```
  例: やや強め
  --vpp-unsharp weight=1.0
  ```

### --vpp-vinverse [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
インタレ解除後に残った縞状の残留を軽減するフィルタ。

- **パラメータ**
  - mode=&lt;vinverse|vinverse2&gt; (default=vinverse)  
    フィルタの動作モード。
  - sstr=&lt;float&gt; (default=2.7, 0.0 - 8.0)  
    contra reference の強度。
  - amnt=&lt;float&gt; (default=255.0, 0.0 - 255.0)  
    8bit スケールでの画素ごとの最大変化量。255.0 で制限なし。
  - scl=&lt;float&gt; (default=0.25, 0.0 - 4.0)  
    残留と参照差分の符号が逆の場合のソフトクリップ係数。
  - thr=&lt;float&gt; (default=0.0, 0.0 - 255.0)  
    8bit スケールでの残留判定閾値。これ未満の画素は変更しない。
  - chroma=&lt;bool&gt; (default=true)  
    色差プレーンにも処理を適用する。

- 使用例
  ```
  --vpp-vinverse
  --vpp-vinverse mode=vinverse2,sstr=2.0,amnt=160,thr=4,chroma=false
  ```

### --vpp-chromashift [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
色差プレーンをシフトし、輝度と色差の位置ずれを補正するフィルタ。

- **パラメータ**
  - x=&lt;float&gt; (default=0.0, -4.0 - 4.0)  
    横方向のシフト量。輝度画素単位で指定する。
  - y=&lt;float&gt; (default=0.0, -4.0 - 4.0)  
    縦方向のシフト量。輝度画素単位で指定する。
  - show=&lt;normal|laplacian&gt; (default=normal)  
    laplacian 診断画像を出力する。
  - auto=&lt;bool&gt; (default=false)  
    冒頭フレームからシフト量を自動検出する。
  - auto_frames=&lt;int&gt; (default=5, 1-100)  
    自動検出で採用する解析フレーム数。
  - auto_min_pairs=&lt;int&gt; (default=200, 10-10000)  
    解析フレームあたりに必要なゼロクロス対応点数。

- 使用例
  ```
  --vpp-chromashift x=1.0,y=-0.5
  --vpp-chromashift auto=true,auto_frames=5
  --vpp-chromashift show=laplacian
  ```

### --vpp-deblock [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
H.264のnon-strong style相当の空間デブロックフィルタ。エンコーダの `--no-deblock` とは異なり、入力画像に対するVPPフィルタとして動作する。

- **パラメータ**
  - qp=&lt;int&gt; (default=24, 0-51)  
    フィルタ強度のQP。
  - alpha=&lt;int&gt; (default=0, -6 - 6)  
    alphaオフセット。
  - beta=&lt;int&gt; (default=0, -6 - 6)  
    betaオフセット。
  - chroma=&lt;bool&gt; (default=false)  
    planar色差プレーンにも適用する。NV12/P010などのsemi-planar色差では無効化される。

- 使用例
  ```
  --vpp-deblock
  --vpp-deblock qp=30,alpha=2,beta=2,chroma=true
  ```

### --vpp-deflicker [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
フレーム間の輝度ゆらぎを統計的に補正する時間方向フィルタ。

- **パラメータ**
  - strength=&lt;float&gt; (default=1.0, 0.0-1.0)  
    補正結果の合成強度。
  - damping=&lt;float&gt; (default=0.8, 0.0-1.0)  
    前フレームの補正量を使った時間方向の減衰。
  - scene_threshold=&lt;float&gt; (default=2.0, 0.5-5.0)  
    シーンチェンジ判定のしきい値。判定されたフレームは補正せず通過する。
  - frames=&lt;int&gt; (default=30, 5-300)  
    参照統計に使用するローリングフレーム数。
  - predictor=&lt;bool&gt; (default=true)  
    predictor-corrector による2段補正を使用する。
  - chroma=&lt;bool&gt; (default=false)  
    色差プレーンにも補正を適用する。

- 使用例
  ```
  --vpp-deflicker
  --vpp-deflicker strength=0.8,damping=0.9,frames=60,predictor=false,chroma=true
  ```

### --vpp-autolevels [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
同一シーン内の近傍フレームの輝度統計に基づき、YUVのレベルと色差のゲインを補正する。`--vpp-deflicker`の直後に適用される。

| パラメータ | 既定値 | 意味 |
|:--|:--|:--|
| autolevel | true | 輝度ヒストグラムから入力レベルを推定する。falseで入力レベルを指定しなければ、画素値の全範囲を使う。 |
| autogamma | false | 平均輝度からガンマを推定する。 |
| gamma | 1.0 | autogammaがfalseのときに使う手動ガンマ(0より大きい値)。 |
| midpoint | 0.5 | 自動ガンマの目標値(0より大きく1未満)。 |
| gammin, gammax | 1/gammax, 1.5 | 自動ガンマの下限(0.1～1.0)と上限(1.0～10.0)。 |
| radius | 7 | 統計に使う前後それぞれのフレーム数。0なら当該フレームのみを使う。 |
| scene_thresh | 20 | シーンチェンジの一次判定のしきい値(0～255)。 |
| sc2_thresh | 12 | 二次判定で使う画素差のしきい値(0～256)。256で二次判定を無効化する。 |
| sc2_perc | 33.33 | 二次判定で必要な変化画素の割合(0%以上100%未満)。 |
| ignore | 1/512 | ヒストグラムの両端から除外する画素の割合(0～0.45)。 |
| ignore_low, ignore_high | ignore | 暗い側と明るい側の除外割合をそれぞれ上書きする。 |
| border, border_l, border_r, border_t, border_b | 0 | 統計から除外する縁の幅を画素単位で指定する。各辺には`border`と各辺の指定値の大きい方を使う。 |
| min_range | 100 | 当該フレームの輝度範囲がこの値より小さいときに補正を弱める。0で無効、64～128で指定する。 |
| input_low, input_high | 自動 | 入力レベルを0～255で上書きする。両方を指定するときは下限を上限より小さくする。 |
| output_low, output_high | 自動 | 出力レベルを0～255で上書きする。既定値はリミテッドレンジで16/235、フルレンジで0/255。 |

入力・出力レベルとシーンチェンジのしきい値は8bit基準で指定し、内部で入力ビット深度に合わせて変換する。入力・出力レベルの自動設定は`-1`で明示できる。レンジには入力のVUIを使う。入力のレンジが未指定で、`--colorrange full`または`--colorrange limited`を明示した場合は、その指定を使う。

- 使用例

  ```
  --vpp-autolevels
  --vpp-autolevels radius=1,border=8,ignore_high=0.01
  --vpp-autolevels autolevel=false,autogamma=true,gammax=10
  ```

Theodor Anschütz、Jim Battle、StainlessSによるAutoLevelsの動作を参考にした。

### --vpp-stab [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
連続フレームの輝度面から位相相関とブロックごとの動き推定を用いて平行移動量を求め、手ぶれを補正するOpenCLフィルタ。
MFXの `--vpp-image-stab` とは別のフィルタ。

- **パラメータ**
  - strength=&lt;float&gt; (default=1.0, 0.0-1.0)  
    補正の強度。0.0で補正なし、1.0で算出した補正量をそのまま適用する。強度を掛ける前の補正量が0.1画素未満の軸は補正しない。
  - damping=&lt;float&gt; (default=0.9, 0.0-1.0)  
    画面位置の時間方向の平滑化係数。大きいほどカメラの動きへの追従が遅くなる。0.0で補正なし。1.0では過去の補正量が時間とともに減衰しない。
  - trust=&lt;float&gt; (default=0.25, 0.0-1.0)  
    ブロックごとの動きの一致度に対するしきい値。輪郭の少ないブロックの重みは小さくなる。しきい値未満では新たな動きを補正せず、過去の補正量をdampingに従って減衰させる。しきい値の半分未満ではシーンチェンジとみなし、補正量をただちに0に戻す。
  - max_shift=&lt;float&gt; (default=8.0, 1.0-256.0)  
    水平・垂直方向それぞれの補正量の上限を輝度画素単位で指定する。一定速度のパンは補正対象から除く。パンの開始時や停止時には一時的に画面が遅れたり行き過ぎたりすることがある。パン速度を差し引いた移動量がどちらかの軸で上限を超えると、そのフレームの移動は両軸とも補正対象から除く。
  - border=&lt;black|clamp|mirror&gt; (default=black)  
    補正後にフレーム外を参照する画素の埋め方。

- 使用例
  ```
  --vpp-stab
  --vpp-stab strength=0.8,damping=0.95,trust=0.3,max_shift=16,border=mirror
  ```

### --vpp-colorfix [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
色かぶりやホワイトバランスを補正するフィルタ。

- **パラメータ**
  - mode=&lt;manual|auto|gray&gt; (default=manual)  
    補正モード。manual は指定した白点/黒点で補正し、auto は色差平均、gray は grayworld 仮定で解析する。
  - space=&lt;auto|rgb|yuv&gt; (default=auto)  
    処理する色空間。auto は mode に応じて選択する。
  - matrix=&lt;auto|bt601|bt709|bt2020&gt; (default=auto)  
    RGB/YUV 変換に使用する行列。auto は入力 VUI と解像度から選択する。
  - white=&lt;rrggbb&gt; (default=ffffff)  
    manual モードの白点。
  - black=&lt;rrggbb&gt; (default=000000)  
    manual モードの黒点。
  - frames=&lt;int&gt; (default=30, 10-5000)  
    auto/gray モードで解析に使用するフレーム数。
  - strength=&lt;float&gt; (default=1.0, 0.0-1.0)  
    auto/gray モードの補正強度。
  - variance_threshold=&lt;float&gt; (default=2.0, &gt;0)  
    フラッシュ/フェードを解析から除外するための分散しきい値。

- 使用例
  ```
  --vpp-colorfix
  --vpp-colorfix white=fff6e8,black=050505
  --vpp-colorfix mode=gray,frames=30,strength=0.7
  ```

### --vpp-dehalo [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
ハロー除去フィルタ。輝度成分に補正を適用し、色差成分は元のままコピーする。

- **パラメータ**
  - mode=&lt;string&gt; (default=legacy, legacy|alpha)  
    フィルタモード。`legacy` は従来実装、`alpha` は高精度なハロー検出経路を使用する。
  - rx=&lt;float&gt; (default=2.0, 0.5 - 10.0)  
    水平方向のハロー半径。
  - ry=&lt;float&gt; (default=2.0, 0.5 - 10.0)  
    垂直方向のハロー半径。
  - darkstr=&lt;float&gt; (default=1.0, 0.0 - 1.0)  
    明るいハローを暗く補正する強度。
  - brightstr=&lt;float&gt; (default=0.0, 0.0 - 1.0)  
    暗いハローを明るく補正する強度。
  - lowsens=&lt;int&gt; (default=50, 0 - 100)  
    感度ランプの下限。
  - highsens=&lt;int&gt; (default=50, 0 - 100)  
    感度ランプの上限。
  - ss=&lt;float&gt; (default=1.5, 1.0 - 4.0)  
    スーパーサンプリング倍率。
  - search_rade=&lt;int&gt; (default=auto, 1 - 10)
    `mode=alpha` のマスク生成で使用するexpand側の探索半径。未指定時は `max(round(max(rx,ry)),3)`。
  - search_radi=&lt;int&gt; (default=search_rade, 1 - 10)
    `mode=alpha` のマスク生成で使用するinpand側の探索半径。未指定時は `search_rade` と同じ。

- 使用例
  ```
  --vpp-dehalo
  --vpp-dehalo mode=alpha,rx=2.4,ry=2.0,darkstr=0.8,brightstr=0.1,lowsens=40,highsens=70,ss=1.5,search_rade=3
  ```

### --vpp-finedehalo [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
細線保護マスクを使ったハロー除去フィルタ。輝度成分に補正を適用し、色差成分は元のままコピーする。

- **パラメータ**
  - mode=&lt;string&gt; (default=alpha, legacy|alpha)  
    内部 dehalo のモード。
  - rx=&lt;float&gt; (default=2.0, 0.5 - 10.0)  
    水平方向のハロー半径。
  - ry=&lt;float&gt; (default=2.0, 0.5 - 10.0)  
    垂直方向のハロー半径。
  - darkstr=&lt;float&gt; (default=1.0, 0.0 - 1.0)  
    明るいハローを暗く補正する強度。
  - brightstr=&lt;float&gt; (default=1.0, 0.0 - 1.0)  
    暗いハローを明るく補正する強度。
  - lowsens=&lt;int&gt; (default=50, 0 - 100)  
    dehalo処理の感度ランプ下限。
  - highsens=&lt;int&gt; (default=50, 0 - 100)  
    dehalo処理の感度ランプ上限。
  - ss=&lt;float&gt; (default=1.5, 1.0 - 4.0)  
    スーパーサンプリング倍率。
  - search_rade=&lt;int&gt; (default=1, 1 - 10)
    `mode=alpha` の内部 dehalo で使用するexpand側の探索半径。
  - search_radi=&lt;int&gt; (default=search_rade, 1 - 10)
    `mode=alpha` の内部 dehalo で使用するinpand側の探索半径。未指定時は `search_rade` と同じ。
  - thmi=&lt;int&gt; (default=80, 0 - 255)  
    エッジマスクの下限しきい値。
  - thma=&lt;int&gt; (default=128, 0 - 255)  
    エッジマスクの上限しきい値。
  - thlimi=&lt;int&gt; (default=50, 0 - 255)  
    弱いエッジマスクの下限しきい値。
  - thlima=&lt;int&gt; (default=100, 0 - 255)  
    弱いエッジマスクの上限しきい値。
  - showmask=&lt;int&gt; (default=0, 0 - 4)  
    デバッグ用マスク出力。1=outside, 2=shrink, 3=edges, 4=strong。
  - excl=&lt;bool&gt; (default=true)  
    強いエッジと近接する弱いエッジの exclusion zone を有効にする。
  - edgeproc=&lt;float&gt; (default=0.0, 0.0 - 1.0)  
    outside マスクに strong エッジマスクを加算する。
  - edge=&lt;string&gt; (default=prewitt)  
    エッジ検出方式。prewitt, sobel, scharr, kirsch, laplacian から選択。

- 使用例
  ```
  --vpp-finedehalo
  --vpp-finedehalo edge=scharr,thmi=60,thma=160,thlimi=30,thlima=120,showmask=4
  ```

### --vpp-hqdering [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
DCTリンギング低減フィルタ。デフォルトでは輝度に補正をかける。

- **パラメータ**
  - mrad=&lt;int&gt; (default=1, 1 - 3)  
    リングマスクの拡張半径。
  - mthr=&lt;int&gt; (default=10, 0 - 255)  
    エッジマスクのしきい値。
  - sigma=&lt;float&gt; (default=1.5, 0.5 - 5.0)  
    ガウスぼかしの sigma。
  - showmask=&lt;bool&gt; (default=false)  
    有効マスクのみを出力する。
  - protect=&lt;bool&gt; (default=true)  
    元のエッジ画素を保護する。
  - edge=&lt;string&gt; (default=log)  
    エッジ検出方式。log, sobel, prewitt, scharr, kirsch, laplacian から選択。
  - thr=&lt;int&gt; (default=0)  
    1ピクセルあたりの変化量の上限。8bitスケール。`0` で無制限。
  - elast=&lt;float&gt; (default=2.0, 1.0 - 3.0)
    `thr` の弾性的な減衰。
  - darkthr=&lt;int&gt; (default=-1)  
    暗くする方向の別上限。`-1` で `thr` に従う。
  - minp=&lt;int&gt; (default=0, 0 - 3)  
    リングマスクから除外するエッジ芯のinpand回数。
  - msmooth=&lt;int&gt; (default=0, 0 - 3)  
    リングマスクの平滑化回数。
  - drrep=&lt;int&gt; (default=0)  
    ぼかしクリップの補修。`0`=off, `1`=入力の3x3最小/最大値へclamp。
  - sharp=&lt;int&gt; (default=0, 0 - 3)  
    contra-sharpening強度。ぼかしで失われた線の強さを、リンギングを戻さない範囲で復元する。
  - planes=&lt;string&gt; (default=y)  
    対象plane。`all`、または `y`, `u`, `v` を `:` 区切りで指定。

- 使用例
  ```
  --vpp-hqdering
  --vpp-hqdering mrad=2,mthr=12,sigma=2.0,protect=true,edge=scharr
  ```

### --vpp-mosquitonr [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
輪郭の周囲に生じるモスキートノイズを抑える。画素ごとに周囲との画素値の差が小さい方向を選び、その方向に沿って平滑化する。既定では輝度だけを処理し、色差はそのまま出力する。

- **パラメータ**
  - `strength=<int>` (既定値16、0～32) 平滑化の強さ。0では入力をそのまま出力する。
  - `restore=<int>` (既定値128、0～128) 原画の低周波成分を戻す割合は指定値を128で割った値になる。0では平滑化のみを行い、128では低周波成分をすべて原画から取る。
  - `radius=<int>` (既定値2、1または2) 方向を調べる範囲。1では3×3、2では5×5の画素を使う。
  - `chroma=<bool>` (既定値off) onでは色差にも同じ設定を適用する。方向は各プレーンで個別に選ぶ。

処理するプレーンは幅・高さともに4画素以上必要。4:2:0で色差も処理する場合は、映像の幅・高さともに8画素以上必要となる。

- 使用例
  ```
  --vpp-mosquitonr
  --vpp-mosquitonr strength=24,restore=64,radius=1,chroma=on
  ```

### --vpp-edgelevel [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
エッジレベル調整フィルタ。輪郭強調用のフィルタ。

- **パラメータ**
  - strength=&lt;float&gt; (default=5.0, -31 - 31)  
    輪郭強調の強さ。より大きな値とすることで、輪郭強調が強力になる。
  
  - threshold=&lt;float&gt;  (default=20.0, 0 - 255)  
    輪郭強調を行わないようにするノイズの閾値。より大きな値ほど大きな輝度の変化をノイズとして扱うようになる。
  
  - black=&lt;float&gt;  (default=0.0, 0-31)  
    輪郭の黒い部分について、より黒くシュートさせて輪郭を強調するようにする。
  
  - white=&lt;float&gt;  (default=0.0, 0-31)  
    輪郭の白く部分について、より白くシュートさせて輪郭を強調するようにする。
  
- 使用例
  ```
  例: やや強め(Aviutl版のデフォルト)
  --vpp-edgelevel strength=10.0,threshold=16.0,black=0,white=0
  
  例: 輪郭の黒い部分を気持ち強める
  --vpp-edgelevel strength=5.0,threshold=24.0,black=6.0
  ```

### --vpp-msharpen [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
エッジ選択型シャープニングフィルタ。

- **パラメータ**
  - strength=&lt;float&gt; (default=1.0, 0.0 - 1.0)  
    シャープニングの強度。
  
  - threshold=&lt;float&gt;  (default=15.0, 0.0 - 255.0)  
    エッジ検出の閾値。
  - slope=&lt;float&gt; (default=0.0, 0.0 -)  
    シグモイドによるソフトマスクの傾き。0.0では従来の二値マスクを使用する。
  - luma_limit=&lt;float&gt; (default=0.0, 0.0 - 255.0)  
    指定値より暗い輝度領域でシャープ化を弱める。0.0では無効。
  - block_protect=&lt;float&gt; (default=0.0, 0.0 - 1.0)  
    検出されたDCTブロック境界付近でシャープ化を弱める。0.0では無効。
  
  - highq=&lt;bool&gt;  (default=true)  
    trueの場合、4方向(対角+水平垂直)でエッジ検出を行う。falseの場合は対角2方向のみ。
  
  - mask=&lt;bool&gt;  (default=false)  
    trueの場合、シャープニングの代わりにエッジマスクを出力する(デバッグ用)。

- 使用例
  ```
  例: デフォルト設定
  --vpp-msharpen
  
  例: やや弱め
  --vpp-msharpen strength=0.5,threshold=20.0

  例: ソフトマスク、暗部抑制、ブロック保護を使用
  --vpp-msharpen strength=0.8,threshold=18.0,slope=8.0,luma_limit=32.0,block_protect=0.5
  ```

### --vpp-cas [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
Contrast Adaptive Sharpeningフィルタ。デフォルトでは輝度へ適用する。

- **パラメータ**
  - sharpness=&lt;float&gt; (default=0.4, 0.0 - 1.0)  
    シャープニングの強度。内部ではCASのpeak値に変換される。
  - hdr=&lt;bool&gt; (default=false)  
    SDR向けのgamma 2.0輝度近似をスキップする。PQやHLGなどのHDR素材で有効にする。
  - chroma=&lt;bool&gt; (default=false)  
    色差planeにもシャープ化を適用する。

- 使用例
  ```
  例: デフォルト設定
  --vpp-cas

  例: 強め
  --vpp-cas sharpness=0.7

  例: HDR素材
  --vpp-cas sharpness=0.5,hdr=true
  ```

### --vpp-warpsharp [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
細線化フィルタ。輪郭調整用のフィルタ。

- **パラメータ**
  - threshold=&lt;float&gt;  (default=128.0, 0 - 255)  
    輪郭検出の閾値。値をあげるほどフィルタの強度が強まる。
  
  - blur=&lt;int&gt;  (default=2)  
    blur処理を行う回数。値をあげるほどフィルタの強度が弱まる。
  
  - type=&lt;int&gt;  (default=0)  
    - 0 ... 13x13のblur処理を行う。
    - 1 ... 5x5のblur処理を行う。より高品質だが、blur回数を多めにする必要がある。
    
  - depth=&lt;float&gt;  (default=16.0, -128.0 - 128.0)  
    warpの深度。値をあげるほどフィルタの強度が強まる。
    
  - chroma=&lt;int&gt;  (default=0)  
    色差の処理方法の指定。
    - 0 ... 輝度ベースの輪郭検出を色差成分にも適用する。
    - 1 ... 各色差成分についてそれぞれ輪郭検出を行う。

  - depth_min=&lt;float&gt;  (default=depthと同じ, -128.0 - 128.0)  
    輪郭マスクが弱い画素に適用するwarp深度。強い輪郭ほど弱めたい場合は `depth_max` より大きい値も指定できる。
  - depth_max=&lt;float&gt;  (default=depthと同じ, -128.0 - 128.0)  
    輪郭マスクが強い画素に適用するwarp深度。
  - edge_thr=&lt;float&gt;  (default=192.0, 1.0 - 255.0)  
    adaptive depth が `depth_max` に到達する輪郭マスク値。8bit基準で指定する。
  - gamma=&lt;float&gt;  (default=1.0, 0.01 - 8.0)  
    adaptive depth の応答カーブ。1.0未満では弱い輪郭への効果が強まり、1.0より大きいと強い輪郭中心に効果がかかる。
  
- 使用例
  ```
  例: type=1を使う場合
  --vpp-warpsharp threshold=128,blur=3,type=1

  例: adaptive depthを使う場合
  --vpp-warpsharp depth=8,depth_min=4,depth_max=12,edge_thr=192,gamma=0.7
  ```

### --vpp-detailsharpen [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
微細なディテールを強調するシャープニングフィルタ。大きな輪郭への強調を抑えつつ、テクスチャや低振幅成分を持ち上げる。

- **パラメータ**
  - z=&lt;float&gt;  (default=4.0, 0.001 - 64.0)  
    ゼロ点。値を大きくすると、小さな輝度差をより弱く扱う。
  - sstr=&lt;float&gt;  (default=1.5, 0.0 - 16.0)  
    強調の強さ。値を大きくするとディテールがより強く持ち上がる。
  - power=&lt;float&gt;  (default=4.0, 1.0 - 16.0)  
    非線形強調の指数。値を大きくすると中程度の振幅のディテールをより優先する。
  - ldmp=&lt;float&gt;  (default=1.0, 0.0 - 1000.0)  
    低振幅成分の抑制。値を大きくするとノイズに近い小さな変化をより抑える。
  - mode=&lt;int&gt;  (default=1, 0 - 1)  
    blur の種類。0 で 3x3 Gauss、1 で 3x3 Box。
  - med=&lt;bool&gt;  (default=false)  
    blur に 3x3 median を追加適用する。

- 使用例
  ```
  例: デフォルト設定
  --vpp-detailsharpen

  例: Gauss blur と median を使い、やや強める
  --vpp-detailsharpen z=3,sstr=2.0,power=3,mode=0,med=true
  ```

### --vpp-maa [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]
アニメ・セル画調の映像向けの masked anti-aliasing を行う。方向別9コストのAAとエッジマスクを組み合わせ、非エッジ部分を壊さずに斜め線のジャギーを低減する。

- **パラメータ**
  - ss=&lt;float&gt; (デフォルト=2.0, 1.0 - 4.0)  
    スーパーサンプリング倍率。
  
  - aa=&lt;int&gt; (デフォルト=48, 0 - 255)  
    輝度のAA強度。
  
  - aac=&lt;int&gt; (デフォルト=aa-8, 0 - 255)  
    色差のAA強度。chroma=on のときのみ使用する。
  
  - mask=&lt;bool&gt; (デフォルト=on)  
    エッジマスクを有効にする。
  
  - mthresh=&lt;int&gt; (デフォルト=7, 1 - 255)  
    エッジ判定の閾値。値を大きくするとエッジとして扱うピクセルが少なくなる。
  
  - chroma=&lt;bool&gt; (デフォルト=off)  
    色差プレーンも処理する。おおよそ50-100%遅くなる。
  
  - show=&lt;int&gt; (デフォルト=0)  
    デバッグ表示。0=通常、1=マスクのみ、2=マスク+AA。
  - edge=&lt;string&gt; (デフォルト=sobel)  
    エッジ検出方法。sobel, prewitt, sobel_full, scharr, kirsch, laplacian から選択する。

- 使用例
  ```
  例: デフォルト設定
  --vpp-maa

  例: 輝度AAをやや強め、エッジ判定を少し強める
  --vpp-maa aa=64,mthresh=8

  例: Scharr エッジ検出を使用する
  --vpp-maa edge=scharr
  ```

### --vpp-detail-enhance &lt;int&gt;
GPUによるディテールの強調を行う。0 - 100 の間でディテール強調の強さを指定する。


### --vpp-rotate &lt;int&gt;

動画を回転させる。 90, 180, 270 度の回転のみに対応。


### --vpp-transform [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]

- **パラメータ**
  - flip_x=&lt;bool&gt;
  
  - flip_y=&lt;bool&gt;
  
  - transpose=&lt;bool&gt;

### --vpp-softlight [&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;],...
フレーム全体の統計に基づく軽い色被り中和・明度正規化・コントラスト/彩度強調を行うフィルタ。

- **パラメータ**
  - mode=&lt;string&gt; (default=neutralize)
    - neutralize: 色被りを中和し、元の明るさを維持する。
    - lightness: 明るさを正規化し、元の色相・彩度を維持する。
    - neutralize_boost_sat: 色被り中和に加えて彩度を強調する。
    - neutralize_full: 色と明るさを中和し、明るさ復元を行わない。
    - neutralize_boost: neutralize_full にRGBコントラスト強調を加える。
    - boost: RGBコントラスト強調のみを行う。
    - saturation: 彩度強調のみを行う。

  - formula=&lt;string&gt; (default=pegtop)
    - pegtop
    - illusionshu
    - w3c

  - skipblack=&lt;bool&gt; (default=false)  
    平均値計算から純黒画素を除外する。レターボックス等の暗部が多いソース向け。

- 使用例
  ```
  例:
  --vpp-softlight
  --vpp-softlight mode=lightness
  --vpp-softlight mode=boost,formula=w3c
  --vpp-softlight mode=neutralize,skipblack=true
  ```

### --vpp-curves [&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;],...  
指定した変換カーブに基づく色調整を行うフィルタ。

- **パラメータ**
  - preset=&lt;float&gt;  
    - none
    - color_negative
    - process
    - darker
    - lighter
    - increase_contrast
    - linear_contrast
    - medium_contrast
    - strong_contrast
    - negative
    - vintage
  
  - m=&lt;string&gt;  
    輝度調整用のカーブの指定。RGB処理後に、ポスト処理として実行される。
  - r=&lt;string&gt;  
    赤成分のカーブの指定。
  
  - g=&lt;string&gt;  
    緑成分のカーブの指定。
  
  - b=&lt;string&gt;  
    青成分のカーブの指定。
  
  - all=&lt;string&gt;  
    全成分のカーブの指定。r,g,bの固有の指定がない場合には、これが適用される。
  - interp=&lt;string&gt; (default=spline)  
    補間方式。`spline` は自然3次スプライン、`pchip` は点間のオーバーシュートを抑える単調3次補間。

- 使用例
  ```
  例:
  --vpp-curves r="0/0.11 0.42/0.51 1/0.95":g="0/0 0.50/0.48 1/1":b="0/0.22 0.49/0.44 1/0.8"
  ```

### --vpp-tweak [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]

- **パラメータ**
  - brightness=&lt;float&gt; (default=0.0, -1.0 - 1.0)  
  
  - contrast=&lt;float&gt; (default=1.0, -2.0 - 2.0)  
  
  - gamma=&lt;float&gt; (default=1.0, 0.1 - 10.0)  
  
  - saturation=&lt;float&gt; (default=1.0, 0.0 - 3.0)  
  
  - hue=&lt;float&gt; (default=0.0, -180 - 180)  
  
  - coring=&lt;bool&gt;  (default=false)

  - start_hue=&lt;float&gt; (default=0.0, 0.0 - 360.0)
  - end_hue=&lt;float&gt; (default=360.0, 0.0 - 360.0)  
    hue/saturation調整を適用する色相角の範囲を制限する。
  - swapuv=&lt;bool&gt;  (default=false)

  - y_offset=&lt;float&gt; (default=0.0, -1.0 - 1.0)  
  - y_gain=&lt;float&gt; (default=1.0, -2.0 - 2.0)  

  - cb_offset=&lt;float&gt; (default=0.0, -1.0 - 1.0)  
  - cb_gain=&lt;float&gt; (default=1.0, -2.0 - 2.0)  

  - cr_offset=&lt;float&gt; (default=0.0, -1.0 - 1.0)  
  - cr_gain=&lt;float&gt; (default=1.0, -2.0 - 2.0)  

  - r_offset=&lt;float&gt; (default=0.0, -1.0 - 1.0)  
  - r_gain=&lt;float&gt; (default=1.0, -2.0 - 2.0)  
  - r_gamma=&lt;float&gt; (default=1.0, 0.1 - 10.0)  

  - g_offset=&lt;float&gt; (default=0.0, -1.0 - 1.0)  
  - g_gain=&lt;float&gt; (default=1.0, -2.0 - 2.0)  
  - g_gamma=&lt;float&gt; (default=1.0, 0.1 - 10.0)  

  - b_offset=&lt;float&gt; (default=0.0, -1.0 - 1.0)  
  - b_gain=&lt;float&gt; (default=1.0, -2.0 - 2.0)  
  - b_gamma=&lt;float&gt; (default=1.0, 0.1 - 10.0)  
  
- 使用例
  ```
  例:
  --vpp-tweak brightness=0.1,contrast=1.5,gamma=0.75
  ```

### --vpp-deband [&lt;param1&gt;=&lt;value1&gt;[,&lt;param2&gt;=&lt;value2&gt;]...]

- **パラメータ**
  - range=&lt;int&gt; (default=15, 0-127)  
    ぼかす範囲。この範囲内の近傍画素からサンプルを取り、ブラー処理を行う。
  
  - sample=&lt;int&gt; (default=1, 0-2)  
    - 設定値：0  
      周辺1画素を参照し、元の画素値を維持したまま処理を行う。
  
    - 設定値：1  
      周辺1画素とその点対称画素の計2画素を参照し、ブラー処理を行う。
  
    - 設定値：2  
      周辺2画素とその点対称画素の計4画素を参照し、ブラー処理を行う。
  
  - thre=&lt;int&gt; (一括設定)
  - thre_y=&lt;int&gt; (default=15, 0-31)
  - thre_cb=&lt;int&gt; (default=15, 0-31)
  - thre_cr=&lt;int&gt; (default=15, 0-31)  
    y,cb,cr 各成分の閾値。この値が高いと階調飛びを減らす一方で、細かい線などが潰れやすくなる。
  
  - dither=&lt;int&gt; (一括設定)
  - dither_y=&lt;int&gt; (default=15, 0-31)
  - dither_c=&lt;int&gt; (default=15, 0-31)  
    y成分と cb+cr成分のディザの強さ。
  
  - seed=&lt;int&gt;  
    乱数シードの変更。 (default=1234)
  
  - blurfirst (default=off)  
    ブラー処理を先にすることでディザ強度を減らしつつ、階調飛びが多い素材での効果を上げる。
    全体的に副作用が強くなり細かい線が潰れやすくなる。
  
  - rand_each_frame (default=off)  
    毎フレーム使用する乱数を変更する。
  - keep_tv_range=&lt;bool&gt; (default=off)  
    出力をbit深度に応じたTVレンジ (`Y: 16-235`, `Cb/Cr: 16-240`) にclampする。
  
- 使用例
  ```
  例:
  --vpp-deband range=31,dither=12,rand_each_frame
  ```


### --vpp-libplacebo-deband [&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;],...

  [libplacebo](https://code.videolan.org/videolan/libplacebo)を使用したバンディング低減フィルタ。Windowsでのみ対応しています。

- **Parameters**
  - iterations=&lt;int&gt;  
    イテレーション数。 (default=1, 0-)
  - threshold=&lt;float&gt;  
    カットオフ閾値。 (default=4.0, 0-)
  - radius=&lt;float&gt;  
    半径 (default=16.0, 0-)
  - grain_y=&lt;float&gt;  
    輝度用の追加ノイズ。 (default=6.0, 0-)
  - grain_c=&lt;float&gt;  
    色差用の追加ノイズ。 (default=grain_y, 0-)
  - dither=&lt;string&gt;  
    ディザリングモード、8bitのみ。
    - none
    - blue_noise (default)
    - ordered_lut
    - ordered_fixed
    - white_noise

  - lut_size=&lt;int&gt;  
    ディザリング用のLUTのサイズ。 (default=64)
    ```2, 4, 8, 16, 32, 64, 128, 256 ```
  
- 使用例
  ```
  例:
  --vpp-libplacebo-deband iterations=1,radius=32
  ```

### --vpp-pad &lt;int&gt;,&lt;int&gt;,&lt;int&gt;,&lt;int&gt;
指定のピクセル数(偶数)分のパディングを行う。左、上、右、下の順にピクセル数で指定する。

### --vpp-overlay [&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;],...
指定の画像を動画上に焼き込む。

- **パラメータ**
  - file=&lt;string&gt;  
    焼き込む画像のパス。
  
  - pos=&lt;int&gt;x&lt;int&gt;  
    焼き込み位置。
  
  - size=&lt;int&gt;x&lt;int&gt;  
    焼き込む画像のサイズ。未指定の場合は、リサイズせず焼き込みを行う。
  
  - alpha=&lt;float&gt; (デフォルト: 1.0 (0.0 - 1.0))  
    焼き込み際の不透明度。
  
  - alpha_mode=&lt;string&gt;  
    - override ... alphaで指定の不透明度で上書きする。 (デフォルト)
    - mul      ... alphaで指定した不透明度を乗算する。
    - lumakey  ... 指定の輝度値で不透明度を設定する。
  
  - lumakey_threshold=&lt;float&gt; (デフォルト: 0.0 (暗い: 0.0 - 1.0 :明るい))  
    透明色にする輝度値。
  
  - lumakey_tolerance=&lt;float&gt; (デフォルト: 0.1 (0.0 - 1.0))  
    透明色にする輝度値の範囲の指定。
  
  - lumakey_softness=&lt;float&gt; (デフォルト: 0.0 (0.0 - 1.0))  
    toleranceに対する透明度の変化の具合を指定。
  
  - loop=&lt;bool&gt;  (default=false)
  
- 使用例
  ```
  --vpp-overlay file=logo.png,pos=1620x780,size=300x300
  --vpp-overlay file=logo.mp4,pos=0x800,alpha_mode=lumakey,lumakey_threshold=0.0,lumakey_tolerance=0.1
  ```

### --vpp-perc-pre-enc
perceptual pre encode filterを有効にする。

### --vpp-mfx-insert-clcopy [&lt;int&gt;]
`InitFilters` の結果、最後のVPPグループがMFX系で終わる場合に、末尾へ OpenCL copy を挿入して最後のグループをOpenCL系にする。

- `0`  
  デフォルト。無効。
- `1`  
  `ENABLE_D3D11=0` のときのみ有効。引数省略時はこれとして扱う。
- `2`  
  `ENABLE_D3D11!=0` でも有効。

### --vpp-anime4k-shader [&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;],...
bloc97 Anime4Kベースの手書きGLSLシェーダによる輝度エンハンス / 2倍アップスケールチェーンを有効にする。
CNNモデルは含まれておらず、そちらを使用する場合は、--vpp-onnx を使用。

1パスで完結するチェーン: オプションのプリフィルタデノイズ → メインGLSLモード → オプションのライン強調/細線化/デノイズ → オプションのハイライトクランプ・アンチリンギング → クロマ処理 → 最終リサイズ。

- **Parameters**
  - mode=&lt;string&gt; (デフォルト: ani4k_original)  
    GLSLバリアントの選択。
    - ani4k_original ... エッジ強調2倍アップスケール (strength 0.5)
    - ani4k_deblur ... エッジ強調2倍アップスケール、より強い (strength 1.0)
    - ani4k_darken_hq ... ライン暗化2倍アップスケール
    - ani4k_thin_hq ... ライン細線化2倍アップスケール
    - ani4k_dog_sharpen ... 1倍 Difference-of-Gaussians シャープ化
    - ani4k_dog ... 2倍 DoGアップスケール
    - ani4k_dtd ... 2倍 暗化+細線化+デブラー複合アップスケール

  - scale=&lt;int&gt; (デフォルト: 2)  
    1 = ソース解像度で強調のみ、2 = 2倍アップスケール + 強調。  
    一部モードはscaleが暗黙的に決まる (dog_sharpen=1, dog/dtd=2)。
  - strength=&lt;float&gt; (デフォルト: 0.50, 範囲: 0.00 - 6.00)  
    強調の強度倍率。mode=ani4k_deblur で値未指定時は自動的に1.0に引き上げ。
  - prefilter_denoise=&lt;string&gt; (デフォルト: off)  
    メインパスの前にデノイズを適用。  
    off / mean / median / mode (bilateral)
  - darken=&lt;string&gt; (デフォルト: off)  
    メインパス後のライン暗化パス。  
    off / hq / fast / veryfast
  - thin=&lt;string&gt; (デフォルト: off)  
    メインパス後のライン細線化パス。  
    off / hq / fast / veryfast
  - denoise=&lt;string&gt; (デフォルト: off)  
    メインパス後のデノイズパス。  
    off / mean / median / mode (bilateral)
  - denoise_intensity, denoise_spatial, denoise_curve, denoise_hist_reg=&lt;float&gt;  
    デノイズパスの詳細パラメータ (上級者向け、省略可)。
  - clamp_highlights=&lt;bool&gt; (デフォルト: false)  
    出力ハイライトをソースのローカル最大値にクランプ (Anime4K Clamp_Highlights)。
  - antiring=&lt;float&gt; (デフォルト: 0, 範囲: 0.0 - 1.0)  
    アンチリンギング強度。各アップスケール輝度ピクセルをソース2x2のmin/maxにクランプし、オーバーシュートリンギングを抑制。
  - chroma_resize=&lt;string&gt; (デフォルト: spline36)  
    scale=2時のU/Vリサイズカーネル。  
    spline36 / bilinear / bicubic / lanczos3 / joint  
    joint = 輝度ガイド付きジョイントバイラテラルクロマ再構築。
  - chroma=&lt;bool&gt; (デフォルト: true)  
    scale=2時にクロマをリサイズするか。falseの場合パススルー。scale=1では常にパススルー。
  - out_res=&lt;WxH&gt;  
    チェーン終端でのリサイズ。2倍アップスケール後に任意の最終サイズに合わせられる。  
    片方の軸に負の値を指定するとアスペクト比を保持 (例: out_res=-2x1080)。
  - resize=&lt;string&gt; (デフォルト: spline16)  
    out_resで使用するリサンプラー。  
    lanczos4 / spline16 / spline36 / jinc144 / nis / bicubic / ...

- 使用例
  ```
  --vpp-anime4k-shader mode=ani4k_original,scale=2
  --vpp-anime4k-shader mode=ani4k_deblur,antiring=0.8,chroma_resize=joint
  --vpp-anime4k-shader mode=ani4k_dog_sharpen,strength=0.6,out_res=1920x1080
  ```

### --vpp-lenscorrection [&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;],...

Brown-Conrady の放射歪み係数でレンズ歪みを補正します。

- k1=&lt;float&gt;, k2=&lt;float&gt;: 放射歪み係数。
- cx=&lt;float&gt;, cy=&lt;float&gt;: 補正中心を画像幅・高さに対する 0.0 - 1.0 で指定します (デフォルト: 0.5)。

```
--vpp-lenscorrection k1=-0.20,k2=0.04
```

### --vpp-v360 [&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;],...

equirect、flat、cubemap 間の投影変換を行います。

- in=&lt;string&gt;, out=&lt;string&gt;: 入出力投影。equirect / flat / cubemap。
- yaw=&lt;float&gt;, pitch=&lt;float&gt;, roll=&lt;float&gt;: 視点回転角度。
- h_fov=&lt;float&gt;: flat 出力の水平画角。
- w=&lt;int&gt;, h=&lt;int&gt;: 出力解像度。

```
--vpp-v360 in=equirect,out=flat,yaw=30,pitch=0,h_fov=90,w=1920,h=1080
```

### --vpp-onnx [&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;],...
OpenVINOバックエンドのCNNフィルタ。ONNX/IRモデルを読み込みGPU上で実行する。  

モデルファイルを [https://github.com/rigaya/HWEnc-onnx-models/releases](https://github.com/rigaya/HWEnc-onnx-models/releases) からダウンロードし、[`--vpp-onnx-model-dir`](#--vpp-onnx-model-dir-string) で展開場所を指定してください。

LinuxではOpenVINO Runtimeの追加インストールが必要です。Ubuntuでの導入方法は[インストール方法の追加オプション](./Install.ja.md#6-追加オプション)を参照してください。

モデルのチャンネル数から前処理/後処理が自動推定されます(1ch=輝度SR, 3ch=RGB, 4ch=RGB+ノイズ, 2ch=グレー+ノイズ, 3→2ch=クロマ)。

- **Parameters**
  - model=&lt;string&gt;  
    .onnx / .xml モデルファイルのパス (必須)。
  - device=&lt;string&gt; (デフォルト: GPU.0)  
    OpenVINOデバイス。GPU.0 / GPU / CPU / AUTO
  - prec=&lt;string&gt; (デフォルト: auto)  
    OpenVINOの推論精度。auto / fp16 / fp32
  - colormatrix=&lt;string&gt; (デフォルト: auto)  
    色行列。[`--colormatrix`](#--colormatrix-string) と同じ名前を受け付ける。`--vpp-onnx` で対応するのは auto / auto_res / smpte170m / bt470bg / bt709 / bt2020nc。
  - colormatrix_out=&lt;string&gt; (デフォルト: auto)  
    出力側 RGB→YUV 変換の色行列。`colormatrix` と同じ名前を受け付ける。auto では `colormatrix` と同じ色行列を使用する。BT.2020/PQ RGB を出力する SDR→HDR モデルでは bt2020nc を指定する。
  - colorrange=&lt;string&gt; (デフォルト: auto)  
    色域。[`--colorrange`](#--colorrange-string) と同じ名前を受け付ける。`--vpp-onnx` で対応するのは auto / tv / limited / pc / full。
  - colorspace=&lt;string&gt; (デフォルト: rgb)  
    3chモデルの色空間。rgb / ycbcr (ArtCNN *_YCbCr 用)
  - noise=&lt;int&gt; (デフォルト: 15, 範囲: 0 - 255)  
    ノイズモデル用のノイズシグマ値。
  - frames=&lt;int&gt; (デフォルト: 1)  
    時系列モデルへ渡すフレームウィンドウのサイズ。3ch RGB フレームをチャンネル軸に連結した `T*3` 入力・3ch 出力モデルで使用します。中央フレームを出力するため、1 以上の奇数を指定してください。
    `models.json` に `frames` が設定された登録モデルでは、その値を優先します。
  - mask=&lt;string&gt;  
    2入力ONNXモデルへ渡すグレースケールマスク画像。白を処理対象、黒を保持領域として渡します。マスクは入力解像度に合わせて読み込まれ、静的なロゴ・ウォーターマークの除去などに使用できます。
  - out_res=&lt;WxH&gt;  
    ネットワーク処理後の最終リサイズ。CNNアップスケール + フィットを1パスで実行できる。  
    片方の軸に負の値を指定するとアスペクト比を保持 (例: out_res=-2x1080)。
  - resize=&lt;string&gt; (デフォルト: lanczos4)  
    out_resで使用するリサンプラー。

- **使用可能なモデル名一覧**

  models.json に登録済みのモデル名は model= で拡張子なしで指定可能 (例: `model=artcnn_c4f32`)。使用するには [`--vpp-onnx-model-dir`](#--vpp-onnx-model-dir-string) でモデルディレクトリを指定する必要がある。
  登録モデルの models.json に `"fp32": true` があり、`prec=auto` の場合は、QSVEnc が自動的に `prec=fp32` を使用する。
  登録モデルの models.json に `"colormatrix_out": "bt2020nc"` があり、`colormatrix_out=auto` の場合は、QSVEnc が登録された出力側色行列を自動的に使用する。

  | ファミリー | 目的 | モデル名 |
  |-----------|------|---------|
  | ArtCNN | 超解像 (dn: ノイズ除去付き, ds: デスケール由来のアーティファクト除去付き) | artcnn_c4f16, artcnn_c4f16_dn, artcnn_c4f16_ds, artcnn_c4f32, artcnn_c4f32_dn, artcnn_c4f32_ds, artcnn_r4f32, artcnn_r4f32_dn, artcnn_r8f64, artcnn_r8f64_chroma, artcnn_r8f64_chroma_dn, artcnn_r8f64_chroma_dn_int8_perf, artcnn_r8f64_chroma_int8_perf, artcnn_r8f64_int8_perf, artcnn_r8f64_jpeg420, artcnn_r8f64_jpeg420_ycbcr, artcnn_r8f64_jpeg444, artcnn_r8f64_jpeg444_ycbcr, artcnn_r8f64_rgb, artcnn_r16f96, artcnn_r16f96_int8_perf, artcnn_r16f128, artcnn_r16f128_int8, artcnn_r16f128_int8_perf |
  | ACNet | 超解像 (輝度2倍) | acnet_s, acnet_s_box, acnet_s_box_hdn, acnet_s_hdn, acnet_m, acnet_m_box, acnet_m_box_hdn, acnet_m_hdn, acnet_l, acnet_l_box, acnet_l_box_hdn, acnet_l_hdn |
  | ARNet | 超解像 (輝度2倍, ACNet後継) | arnet_s, arnet_s_box, arnet_s_box_hdn, arnet_s_hdn, arnet_m, arnet_m_box, arnet_m_box_hdn, arnet_m_hdn, arnet_l, arnet_l_box, arnet_l_box_hdn, arnet_l_hdn, arnet_xl, arnet_xl_box, arnet_xl_box_hdn, arnet_xl_hdn |
  | FSRCNNX | 超解像 | fsrcnnx_s, fsrcnnx_s_dp, fsrcnnx_m, fsrcnnx_m_dp |
  | Anime3D | 超解像 (3D/CG向け2倍) | anime3d_aa_x2, anime3d_x2 |
  | Anime4K Restore | 復元 (等倍、ディテール/ブロックノイズ復元) | anime4k_restore_cnn_l, anime4k_restore_cnn_soft_l, anime4k_restore_cnn_soft_ul, anime4k_restore_cnn_soft_vl, anime4k_restore_cnn_ul, anime4k_restore_cnn_vl |
  | Anime4K Upscale CNN | 超解像 | anime4k_upscale_cnn_s, anime4k_upscale_cnn_s_dn, anime4k_upscale_cnn_m, anime4k_upscale_cnn_m_dn, anime4k_upscale_cnn_l, anime4k_upscale_cnn_l_dn, anime4k_upscale_cnn_ul, anime4k_upscale_cnn_ul_dn, anime4k_upscale_cnn_vl, anime4k_upscale_cnn_vl_dn |
  | Anime4K GAN | 超解像 (GAN) | anime4k_gan_s_x2, anime4k_gan_m_x2, anime4k_gan_l_x3, anime4k_gan_vl_x3, anime4k_gan_ul_x4, anime4k_gan_uul_x4 |
  | HDRTVNet++ | SDR→HDR変換 (stable: 時間的な明滅を抑える固定カラーマッピング) | hdrtvnetpp_agcm_dynamic, hdrtvnetpp_agcm_stable, hdrtvnetpp_ensemble_dynamic, hdrtvnetpp_ensemble_stable |
  | HDRTVDM | SDR→HDR変換(等倍、出力はBT.2020/PQ) | hdrtvdm, hdrtvdm_3dm, hdrtvdm_davinci |
  | FBCNN | JPEGブロックノイズ除去 (flexはnoise=で品質係数を指定) | fbcnn_color_blind, fbcnn_gray_blind, fbcnn_color_flex, fbcnn_gray_flex |
  | NAFNet | モーションぼけ除去/ノイズ除去 (等倍) | nafnet_gopro_width32, nafnet_reds_width64, nafnet_sidd_width32, nafnet_sidd_width64 |
  | İvme | 等倍ノイズ除去(noise=でσ、省略時15) | ivme_denoise_v1 |
  | Restormer | 実写ノイズ除去(等倍) | restormer_real_denoising |
  | super-image | 軽量超解像 (2x/3x/4x) | pan_2x/3x/4x, pan_bam_2x/3x/4x, carn_2x/3x/4x, carn_bam_2x/3x/4x, a2n_2x/3x/4x, awsrn_bam_2x/3x/4x, msrn_2x/3x/4x, msrn_bam_2x/3x/4x |
  | WebSR | 超解像 | websr_cnn2x_s_rl, websr_cnn2x_s_an, websr_cnn2x_s_3d, websr_cnn2x_m_rl, websr_cnn2x_m_an, websr_cnn2x_m_3d, websr_cnn2x_l_rl, websr_cnn2x_l_an, websr_cnn2x_l_3d |
  | waifu2x CUNet | 超解像/ノイズ除去 | waifu2x_cunet_scale2x, waifu2x_cunet_noise0, waifu2x_cunet_noise0_scale2x, waifu2x_cunet_noise1, waifu2x_cunet_noise1_scale2x, waifu2x_cunet_noise2, waifu2x_cunet_noise2_scale2x, waifu2x_cunet_noise3, waifu2x_cunet_noise3_scale2x |
  | waifu2x UpConv7 | 超解像/ノイズ除去 | waifu2x_upconv7_art_scale2x, waifu2x_upconv7_art_noise0_scale2x, waifu2x_upconv7_art_noise1_scale2x, waifu2x_upconv7_art_noise2_scale2x, waifu2x_upconv7_art_noise3_scale2x, waifu2x_upconv7_photo_scale2x, waifu2x_upconv7_photo_noise0_scale2x, waifu2x_upconv7_photo_noise1_scale2x, waifu2x_upconv7_photo_noise2_scale2x, waifu2x_upconv7_photo_noise3_scale2x |
  | waifu2x VGG7 | 超解像/ノイズ除去 | waifu2x_vgg7_art_scale2x, waifu2x_vgg7_art_noise0, waifu2x_vgg7_art_noise1, waifu2x_vgg7_art_noise2, waifu2x_vgg7_art_noise3, waifu2x_vgg7_art_y_scale2x, waifu2x_vgg7_art_y_noise1, waifu2x_vgg7_art_y_noise2, waifu2x_vgg7_art_y_noise3, waifu2x_vgg7_photo_scale2x, waifu2x_vgg7_photo_noise0, waifu2x_vgg7_photo_noise1, waifu2x_vgg7_photo_noise2, waifu2x_vgg7_photo_noise3, waifu2x_vgg7_ukbench_scale2x |
  | Real-CUGAN | 超解像/ノイズ除去 (アニメ向け) | up2x_latest_no_denoise, up2x_latest_conservative, up2x_latest_denoise1x, up2x_latest_denoise2x, up2x_latest_denoise3x, up3x_latest_no_denoise, up3x_latest_conservative, up3x_latest_denoise3x, up4x_latest_no_denoise, up4x_latest_conservative, up4x_latest_denoise3x, upcunet2x_no_denoise, upcunet2x_no_denoise_int8, upcunet2x_no_denoise_int8_v2 |
  | Real-ESRGAN | 超解像 | realesr_animevideov3, realesr_general_x4v3, realesr_general_wdn_x4v3, realesrgan_anime_6b, realesrgan_anime_6b_int8, realesrgan_anime_6b_int8_v3, realesrgan_x2plus, realesrgan_x4plus, realesrgan_x4plus_anime_6b, realesrnet_x4plus |
  | PULSE | 実写2倍拡大 | 2x_pulse_fast |
  | LiveActionV1 | 実写修復・2倍拡大 | 2xliveactionv1_span_490000 |
  | VHS2HD | VHS修復・2倍拡大 | 2xvhs2hd-realplksr |
  | BSRGAN | 超解像 (実写、劣化復元) | bsrgan, bsrganx2, bsrnet |
  | RAVU | 超解像 | ravu_lite_r2, ravu_lite_r3, ravu_lite_r4, ravu_r2, ravu_r3, ravu_r4, ravu_3x_r2, ravu_3x_r3, ravu_3x_r4, ravu_zoom_2x_r2, ravu_zoom_2x_r2_ar, ravu_zoom_3x_r2, ravu_zoom_3x_r2_ar, ravu_zoom_4x_r2, ravu_zoom_4x_r2_ar, ravu_zoom_2x_r3, ravu_zoom_2x_r3_ar, ravu_zoom_3x_r3, ravu_zoom_3x_r3_ar, ravu_zoom_4x_r3, ravu_zoom_4x_r3_ar |
  | EDSR | 超解像 | edsr_baseline_x2, edsr_baseline_x3, edsr_baseline_x4 |
  | EDVR | 時系列超解像(frames=5、固定解像度) | edvrm_x4_128x128_frames5, edvrm_x4_160x88_frames5 |
  | ESRGAN/FSSR/RealSR | 超解像 | esrgan, fssr_dped, fssr_jpeg, realsr_dped, realsr_jpeg |
  | NNEDI3 | 超解像 (2倍拡大) | nnedi3_nns16_win8x4, nnedi3_nns16_win8x6, nnedi3_nns32_win8x4, nnedi3_nns32_win8x6, nnedi3_nns64_win8x4, nnedi3_nns64_win8x6, nnedi3_nns128_win8x4, nnedi3_nns128_win8x6, nnedi3_nns256_win8x4, nnedi3_nns256_win8x6 |
  | KAIR Denoise | ノイズ除去 | dncnn3, dncnn_15, dncnn_25, dncnn_50, dncnn_color_blind, dncnn_gray_blind, drunet_color, drunet_color_int8, drunet_gray, drunet_deblocking_color, drunet_deblocking_grayscale, fdncnn_color, fdncnn_color_clip, fdncnn_gray, fdncnn_gray_clip, ffdnet_color, ffdnet_color_clip, ffdnet_gray, ffdnet_gray_clip |
  | KAIR SR | 超解像 | dpsr_x2, dpsr_x2_int8, dpsr_x3, dpsr_x4, dpsr_x4_gan, srmd_x2, srmd_x3, srmd_x4, srmdnf_x2, srmdnf_x3, srmdnf_x4 |

- 使用例
  ```
  --vpp-onnx model=artcnn_c4f32
  --vpp-onnx model=waifu2x_cunet_noise2_scale2x,noise=25
  --vpp-onnx model=anime4k_restore_cnn_l,out_res=-2x1080
  --vpp-onnx model=hdrtvnetpp_agcm_dynamic,colormatrix=bt709 --output-depth 10 --colormatrix bt2020nc --colorprim bt2020 --transfer smpte2084
  --vpp-onnx model=hdrtvnetpp_agcm_stable,colormatrix=bt709 --output-depth 10 --colormatrix bt2020nc --colorprim bt2020 --transfer smpte2084
  --vpp-onnx model=hdrtvdm,colormatrix=bt709 --output-depth 10 --colormatrix bt2020nc --colorprim bt2020 --transfer smpte2084
  --vpp-onnx model=ivme_denoise_v1,noise=15
  --vpp-onnx model=restormer_real_denoising
  --vpp-onnx model=2x_pulse_fast
  ```

### --vpp-onnx-deint [&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;],...
OpenVINO の ONNX モデルを使うデインターレースフィルタ。モデルは `onnx_deint_models.json` に登録された名前で選択し、ONNX/IR ファイルの直接パスは受け付けない。マニフェストの `architecture` は内部メタデータであり、コマンドラインから選択できない（`arch=` パラメータはない）。

`stdeint` と `stdeint_fast` は ST-DeInt（3ch入力、半分の高さの6ch出力）、`DDD` は DDD（3フィールドを転置した9ch入力、3ch出力）の登録名。`mode=bob` は入力1フレームから2枚のプログレッシブフレームを出力してフレームレートを2倍にし、`mode=normal` は表示順で先のフィールドを基準に1枚出力する。TFF/BFF のフィールド順を維持し、プログレッシブ入力はニューラル推論せずパススルーする。


入力は8bit YUV420のみで、高さは偶数（4以上）である必要がある。ST-DeInt は指定した OpenVINO デバイスで実行し、通常はGPUを使用するが `device=CPU` も指定できる。DDD はテンソルのpackと出力weaveをホストメモリで行い、推論自体は指定デバイスで実行する。LinuxではOpenVINO Runtimeが必要。

- **パラメータ**
  - enable=&lt;bool&gt; (このオプション指定時のデフォルト: true)  
    フィルタを有効/無効にする。
  - model=&lt;string&gt; (必須)  
    [`--vpp-onnx-model-dir`](#--vpp-onnx-model-dir-string) 配下の `onnx_deint_models.json` に登録された名前。`stdeint`、`stdeint_fast`、`DDD` などを指定し、ファイルパスは指定しない。
  - device=&lt;string&gt; (デフォルト: GPU.0)  
    OpenVINOデバイス。GPU.0 / GPU / CPU / AUTO / NPU。
  - precision=&lt;string&gt; (デフォルト: fp32)  
    推論精度。fp32 / auto。
  - mode=&lt;string&gt; (デフォルト: bob)  
    出力方式。bob / normal。
  - colormatrix=&lt;string&gt; (デフォルト: auto)  
    入力色行列。auto / auto_res / bt709 / smpte170m / bt470bg / bt2020nc。
  - colorrange=&lt;string&gt; (デフォルト: auto)  
    入力色域。auto / limited (tv) / full (pc)。

DDDとvhs-restoreのモデル・ライセンス・`onnx_deint_models.json`は、[HWEnc-onnx-models](https://github.com/rigaya/HWEnc-onnx-models)のデインターレース用アーカイブに収録する。ST-DeIntはライセンスが未確定のため標準の取得・生成・配布対象に含めない。

```
--vpp-onnx-model-dir C:\models\HWEnc-onnx-models
--vpp-onnx-deint model=DDD,mode=normal,device=CPU,precision=auto
```

VHS修復モデルはこのオプションでは使用できない。[`--vpp-vhs-restore`](#--vpp-vhs-restore-param1value1param2value2)を使用すること。

### --vpp-vhs-restore [&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;],...
PAL/SECAM向けのVHS修復モデルを適用し、その後にGPU版Bwdifでデインターレースする。修復モデル自体は欠落フィールドを生成するデインターレースモデルではない。`--vpp-onnx-deint`および他のデインターレースフィルターとは併用できない。

偶数行のフィールドを上段、奇数行を下段へ配置して推論し、元の行順へ戻してからBwdifを適用する。ノイズ除去は追加しない。映像の並べ替え・推論・補間は共有OpenCLのGPU経路で実行し、ホスト経路へフォールバックしない。

入力は8bit YUV420、高さは4の倍数。TFF/BFFを維持し、Bwdifの前後フレーム参照により1フレーム遅延する。プログレッシブ入力は修復せず、bobでは2枚に複製して出力する。

- model=&lt;string&gt;（必須）：`vhs_restore_pal`または`vhs_restore_secam`。モデル配置先は[`--vpp-onnx-model-dir`](#--vpp-onnx-model-dir-string)で指定する。
- enable=&lt;bool&gt;：true（デフォルト）/ false。
- mode=&lt;string&gt;：bob（デフォルト、倍フレームレート）/ normal（元のフレームレート）。
- precision=&lt;string&gt;：fp32（デフォルト）/ auto。
- colormatrix=&lt;string&gt;：auto（デフォルト）/ auto_res / bt709 / smpte170m / bt470bg / bt2020nc。
- colorrange=&lt;string&gt;：auto（デフォルト）/ limited（tv）/ full（pc）。
- device=&lt;string&gt;：GPU.0（デフォルト）/ GPU / AUTO。共有GPU経路が必要で、CPUは使用できない。

```
--vpp-onnx-model-dir C:\models\HWEnc-onnx-models
--vpp-vhs-restore model=vhs_restore_pal,mode=bob,precision=fp32
```

### --vpp-onnx-model-dir &lt;string&gt;
登録済みONNXモデルのmodels.jsonおよびモデルファイルが格納されたディレクトリを指定する。

`--vpp-onnx model=<モデル名>` で短縮名を使用する場合は、このオプションの指定が必要。

モデルファイルは [https://github.com/rigaya/HWEnc-onnx-models/releases](https://github.com/rigaya/HWEnc-onnx-models/releases) からダウンロードできる。
zipファイルをダウンロードして任意のディレクトリに展開し、そのディレクトリを指定する。

`--vpp-onnx-deint`と`--vpp-vhs-restore`では、デインターレース用アーカイブを展開したルートディレクトリを指定する。`vhs_restore_pal`/`vhs_restore_secam`とDDDは同梱の`onnx_deint_models.json`から解決する。

```
--vpp-onnx-model-dir C:\models\HWEnc-onnx-models
```

### --vpp-onnx-cache-dir &lt;string&gt;
コンパイル済みONNXモデルのキャッシュ先ディレクトリを指定する。

以降の実行でOpenVINOのモデル再コンパイルを省略できる。

```
--vpp-onnx-cache-dir C:\models\HWEnc-onnx-cache
```

### --vpp-rife-ov [&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;],...
OpenVINOでRIFE v4.x ONNXモデルを実行するフレーム補間フィルタ。入力は8bit YUV420で、幅・高さは32の倍数である必要がある。

- **Parameters**
  - model=&lt;string&gt;  
    登録済みRIFE v4.xモデル名、またはONNX/IRモデルのパス (必須)。`--vpp-onnx-model-dir` 指定時は、`rife_ov_models.json` の `rife_v4_6` のようなモデル名を使用できる。互換性のため、`/`、`\\`、`.` を含む値は直接パスとして扱う。
  - multi=&lt;int&gt; (デフォルト: 2、範囲: 2以上)  
    フレームレート倍率。
  - device=&lt;string&gt; (デフォルト: GPU.0)  
    OpenVINOデバイス。GPU.0 / GPU / CPU / AUTO / NPU。
  - colormatrix=&lt;string&gt; (デフォルト: auto)  
    auto / bt601 / bt709 / bt2020。
  - colorrange=&lt;string&gt; (デフォルト: auto)  
    auto / tv / pc。

  ```
  --vpp-onnx-model-dir C:\models\HWEnc-onnx-models --vpp-rife-ov model=rife_v4_6,multi=2
  --vpp-rife-ov model=C:\models\rife_v4.6.onnx,multi=2
  ```

### --vpp-ai-frameinterp [&lt;param1&gt;=&lt;value1&gt;][,&lt;param2&gt;=&lt;value2&gt;],...
AIベースのフレーム補間を用いて、フレームレートを倍にする。

- **Parameters**
  - scd=&lt;bool&gt; (デフォルト: false)  
    シーンチェンジ検出を有効にする。

### --vpp-perf-monitor
有効になったフィルタの平均処理時間を最後に出力する。計測のためフィルタごとに同期をとるため、全体的な速度は低下することに注意(あくまでも個々のフィルタの性能測定用)


## 制御系のオプション

### --parallel [&lt;int&gt;] or [&lt;string&gt;]
ファイル分割による並列エンコードを行う。入力ファイルを複数のチャンクに分割し、それぞれを別スレッドで並列にエンコードすることで、処理を高速化する。

- **制約事項**
  以下の場合、並列エンコードは利用できず、自動的に無効化されます。
  - 入力がパイプの場合
  - 入力がシーク不可能な場合
  - フレームのタイムスタンプが不安定な場合
  - エンコードしない場合 (-c raw)
  - --dynamic-rcが指定されている場合
  - --trimオプションが指定されている場合
  - --timecodeオプションが指定されている場合
  - --tcfile-inオプションが指定されている場合
  - --keyfileオプションが指定されている場合
  - --key-on-chapterオプションが有効な場合
  - ssim/psnr/VMAF/libvshipの評価が有効な場合
  - --vpp-subburn（字幕焼きこみ）が指定されている場合
  - --vpp-fruc（フレーム補間）が有効な場合

- **並列時の速度について**

  並列エンコードではファイルを分割し、複数のエンコーダを並列で動作させることで高速化します。
  出力は順次行われるため、ログに表示される速度には最初のエンコーダの担当範囲が終わるまで、
  他のエンコーダの速度は反映されません。従って見かけ上後半に行くほどfpsが上がるように見えます。
  
  最大限の高速化を得るには使用する複数のGPUが対称であることが望ましいです。
  すなわちGPUのエンコーダの世代、GPUの性能、PCIe接続帯域などが一致しているほど、より大きく高速化できます。

  またdGPUなどでMedia Function Unitを複数搭載している場合、
  その数分並列させるとさらなる性能を引き出せる可能性があります。
  この時、CPUに十分な性能があればhwデコードよりもswデコードの方が高速に処理できる場合があります。

- **使用例**
  ```
  例: 自動で並列数を決定
  --parallel auto

  例: 3並列で実行
  --parallel 3
  ```

### --parallel-force-large-memory-filters
GPUメモリ使用量の大きいフィルタに対して --parallel の並列数の自動制限が適用される場合、その制限を無効化する。

GPUメモリ不足によるエラーや性能低下が起きやすくなるため、十分なGPUメモリがある場合のみ指定する。

### -a, --async-depth &lt;int&gt;
QSVパイプラインに先行投入するフレーム数を指定する。

QSVのパイプライン(Decode, VPP, Encode)に指定量のフレームを余剰に投入する。これによりパイプラインの並列動作を容易にし、QSV/GPUの稼働率を向上させ、処理が高速化する。デフォルトでは3フレームとなる。ただし、--vpp-kfm / --vpp-rtgmc を使用する場合は8フレームとなる。(たとえば、エンコードのみなら4、エンコードとデコードなら6...)
多くすると高速化する可能性もあるが、メモリ使用量が増えるほか、キャッシュ効率が悪くなり、遅くなる可能性もある。

### --input-buf &lt;int&gt;
読み込み用のフレームバッファサイズ。　(default = 3)

### --output-buf &lt;int&gt;
出力バッファサイズをMB単位で指定する。デフォルトは8、最大値は128。0で使用しない。

出力バッファはディスクへの書き込みをアプリケーション側で制御し、バッファサイズ分たまるまで書き出さないようにする。
これにより、ディスクへの書き込み単位が大きくなり、エンコード中のディスクへの読み書きの混在を防ぎ、高速化が期待できる。
またディスク上でのファイルの断片化の抑止も期待できる。

一方、あまり大きく設定しすぎると、逆に遅くなることがあるので注意。基本的にはデフォルトのままで良いと思われる。

file以外のプロトコルを使用する場合には、この出力バッファは使用されず、この設定は反映されない。
また、出力バッファ用のメモリは縮退確保するので、必ず指定した分確保されるとは限らない。

### --mfx-thread &lt;int&gt;
QSVパイプライン駆動用のスレッド数を2以上の値から指定する。(デフォルト: -1 ( = 自動)) Windowsでのみ使用可能です。

### --gpu-copy
GPU-CPU間のメモリコピーをGPUを使用して実行します。

### --output-thread &lt;int&gt;
出力スレッドを使用するかどうかを指定する。
出力スレッドを使用すると、メモリ使用量が増加するが、エンコード速度が向上する場合がある。

- **パラメータ**  
  - -1 ... 自動(デフォルト)
  -  0 ... 使用しない
  -  1 ... 使用する  

### --min-memory
QSVEncCの使用メモリ量を最小化する。下記オプションに同じ。
```
--output-thread 0 --audio-thread 0 --mfx-thread 2 -a 1 --input-buf 1 --output-buf 
```

### --(no-)timer-period-tuning
Windowsのタイマー精度を向上させ、高速化する。いわゆるtimeBeginPeriod(1)。Windowsのみ。

### --log &lt;string&gt;
ログを指定したファイルに出力する。

### --log-level [&lt;param1&gt;=]&lt;value&gt;[,&lt;param2&gt;=&lt;value&gt;]...
ログ出力の段階を選択する。不具合などあった場合には、```--log-level debug --log log.txt```のようにしてデバッグ用情報を出力したものをコメントなどで教えていただけると、不具合の原因が明確になる場合があります。

- **レベル**
  - trace ... フレームごとに情報を出力
  - debug ... デバッグ情報を追加で出力
  - info ... 一般的なエンコード情報を表示、デフォルト
  - warn ... エラーと警告を表示
  - error ... エラーのみ表示
  - quiet ... ログ出力を停止

- **対象**  
  ログ出力レベルの設定対象の指定。省略した場合は、```all```として扱う。
  - all ... すべて
  - app ... libav, libass, perfmonitor, amf を除いたすべて
  - device ... デバイス初期化関連
  - core ... アプリケーションのコア部分 (core_progress, core_result含む)
  - core_progress ... 進捗表示
  - core_result ... 結果表示
  - parallel ... 並列処理関連
  - gpu_select ... GPU自動選択
  - decoder ... デコーダ関連
  - input ... ファイル読み込み関連
  - output ... ファイル書き出し関連
  - vpp ... vppフィルタ関連
  - amf ... amfライブラリ関連
  - opencl ... opencl関連
  - libav ... libavライブラリ内部のログ出力
  - libass ... assライブラリ関連
  - perfmonitor ... パフォーマンスモニタ関連

- 使用例
  ```
  例: デバッグ出力
  --log-level debug
  
  例: 周辺ライブラリを除いたログ出力をデバッグ出力に
  --log-level app=debug
  
  例: 進捗表示のみ
  --log-level error,core_progress=info
  ```

### --log-opt &lt;param1&gt;=&lt;value&gt;[,&lt;param2&gt;=&lt;value&gt;]...
ログ関係の追加オプションの指定。

- **パラメータ**  
  - addtime (デフォルト=off)  
    ログの各行に時刻を表示するように。

  - addlevel (デフォルト=off)  
    ログの各行にログレベルを表示するように。

  - color (デフォルト=on)
    ログの色表示の切り替え。

### --log-framelist [&lt;string&gt;]
avsw/avhw読み込み時のデバッグ情報出力。

### --log-packets [&lt;string&gt;]
avsw/avhw読み込み時のデバッグ情報出力。

### --log-mux-ts [&lt;string&gt;]
デバッグ情報出力。

### --thread-affinity [&lt;string1&gt;=]{&lt;string2&gt;[#&lt;int&gt;[:&lt;int&gt;]...] or 0x&lt;hex&gt;}
プロセスやスレッドのスレッドアフィニティを設定する。具体的な指定方法は例を確認してください。

- **対象** (&lt;string1&gt;)
  スレッドアフィニティを設定する対象を指定する。省略された場合は"all"。
  
  - all ... 下記すべてを対象とする
  - process ... プロセス全体
  - main ... メインスレッド
  - decoder ... avhwデコード用スレッド
  - csp ... CPUの色空間変換用スレッド
  - input ... 読み込み用スレッド
  - encoder ... エンコーダパイプラインのバックグラウンドスレッド
  - output ... 出力用スレッド
  - audio ... 音声処理用スレッド
  - perfmonitor ... パフォーマンス測定用スレッド
  - videoquality ... ssim/psnr/VMAF/libvship算出用スレッド
  - cltask ... OpenCLタスクのacquire/releaseワーカー(--opencl-task-threadsで有効化)
  
- **スレッドアフィニティ** (&lt;string2&gt;)
  - all ... 全スレッド(制限なし)
  - pcore ... performanceコアに割り当てる(hybridアーキテクチャのみ有効)
  - ecore ... efficiencyコアに割り当てる(hybridアーキテクチャのみ有効)
  - logical ... "#"以降に指定する論理コアに割り当て
  - physical ... "#"以降に指定する物理コアに割り当て
  - cachel2 ... "#"以降に指定するL2キャッシュを共有するコアに割り当て
  - cachel3 ... "#"以降に指定するL3キャッシュを共有するコアに割り当て
  - <hex> ... 0x<hex>の16進数で直接指定 (start /affinityと同じ)
  
- 使用例
  ```
  例: プロセス全体を物理コア0,1,2,5,6に割り当て
  --thread-affinity process=physical#0-2:5:6
  
  例: プロセス全体を論理コア0,1,2,3に割り当て
  --thread-affinity process=0x0f
  --thread-affinity process=logical#0-3
  --thread-affinity process=logical#0:1:2:3
  
  例: hybridアーキテクチャでパフォーマンス測定用スレッドをefficiencyコアに割り当て
  --thread-affinity perfmonitor=ecore
  
  例: Ryzen CPUでプロセス全体を最初のCCXのみに割り当て
  --thread-affinity process=cachel3#0
  ```

### --thread-priority [&lt;string1&gt;=]&lt;string2&gt;[#&lt;int&gt;[:&lt;int&gt;]...]
プロセスやスレッドの優先度を設定する。[Windowsのみ有効]  

- **対象** (&lt;string1&gt;)
  設定する対象を指定する。省略された場合は"all"。
  
  - all ... 下記すべてを対象とする
  - process ... プロセス全体
  - main ... メインスレッド
  - decoder ... avhwデコード用スレッド
  - csp ... CPUの色空間変換用スレッド
  - input ... 読み込み用スレッド
  - encoder ... エンコーダパイプラインのバックグラウンドスレッド
  - output ... 出力用スレッド
  - audio ... 音声処理用スレッド
  - perfmonitor ... パフォーマンス測定用スレッド
  - videoquality ... ssim/psnr/VMAF/libvship算出用スレッド
  - cltask ... OpenCLタスクのacquire/releaseワーカー(--opencl-task-threadsで有効化)
  
- **優先度** (&lt;string2&gt;)
  - background, idle, lowest, belownormal, normal (default), abovenormal, highest

### --thread-throttling [&lt;string1&gt;=]&lt;string2&gt;[#&lt;int&gt;[:&lt;int&gt;]...]
プロセスやスレッドのスケジューリングの方針を設定する。 [Windowsのみ有効]  

- **対象** (&lt;string1&gt;)
  設定する対象を指定する。省略された場合は"all"。
  
  - all ... 下記すべてを対象とする
  - main ... メインスレッド
  - decoder ... avhwデコード用スレッド
  - csp ... CPUの色空間変換用スレッド
  - input ... 読み込み用スレッド
  - encoder ... エンコーダパイプラインのバックグラウンドスレッド
  - output ... 出力用スレッド
  - audio ... 音声処理用スレッド
  - perfmonitor ... パフォーマンス測定用スレッド
  - videoquality ... ssim/psnr/VMAF/libvship算出用スレッド
  - cltask ... OpenCLタスクのacquire/releaseワーカー(--opencl-task-threadsで有効化)
  
- **優先度** (&lt;string2&gt;)
  - unset (default) ... エンコード設定により自動的に決定
  - auto            ... OSに自動的に決定させる。
  - on              ... 電力効率を優先したスケジューリングを行う。
  - off             ... パフォーマンスを優先したスケジューリングを行う。

- 使用例
  ```
  例: 出力スレッドとパフォーマンス測定用スレッドを電力効率を優先したスケジューリングに設定
  --thread-throttling output=on,perfmonitor=on
  
  例: メインスレッドと読み込みスレッドをパフォーマンスを優先したスケジューリングに設定
  --thread-throttling main=off,input=off
  ```

### --option-file &lt;string&gt;
使用するオプションを記載したファイルを指定する。
1行に複数のオプションを記載できるが、改行は空白として扱われるので、
ひとつのオプション名やその値が行をまたがってはならない。

### --benchmark &lt;string&gt;
ベンチマークモードを実行し、結果を指定されたファイルに出力する。

### --bench-quality "all" or &lt;int&gt;[,&lt;int&gt;]...
ベンチマークの対象とする"--quality"のリスト。デフォルトは"best,balanced,fastest"。"all"とすると7種類のすべての品質設定についてベンチマークを行う。

### --max-procfps &lt;int&gt;
エンコード速度の上限を設定。デフォルトは0 ( = 無制限)。
複数本QSVEncでエンコードをしていて、ひとつのストリームにCPU/GPUの全力を奪われたくないというときのためのオプション。

- 使用例
  ```
  例: 最大速度を90fpsに制限
  --max-procfps 90
  ```

### --avoid-idle-clock &lt;string&gt;[=&lt;float&gt;]  
わずかな軽い負荷をかけ、エンコード中GPUクロックがアイドルクロックになるのを防止し、エンコード速度が大きく低下するのを防ぐ。OpenCLが必要。

- **mode** (&lt;string&gt;)  
  - off
  - auto [default]
  - on

  "auto"は、「dGPU使用」かつ「OpenCLフィルタを使用しない」など、本機能が有効と思われるいくつかの条件を満たすときのみ本機能を動作させる。

- **value** (&lt;int&gt;)  
  省略可。目標とするダミー負荷のパーセント。値を省略した時は、0.01%程度のわずかな負荷をかける。

- 使用例
  ```
  Example: この機能を無効に
  --avoid-idle-clock off

  Example: この機能を常に使用し、目標負荷を0.02%に変更する例
  --avoid-idle-clock on=0.02
  ```

### --lowlatency
エンコード遅延を低減するモード。最大エンコード速度(スループット)は低下するので、通常は不要。

### --fallback-bitdepth
有効にすると、利用可能なGPUがすべて10bitエンコードに非対応の場合、自動的に8bitエンコードにフォールバックします。複数GPUがあり、10bitエンコードに対応するGPUが存在する場合は、そのGPUが優先して選択されます。

### --avsdll &lt;string&gt;
使用するAvsiynth.dllを指定するオプション。特に指定しない場合、システムのAvisynth.dllが使用される。

### --vsdir &lt;string&gt; [Windows専用]
VapoursynthのPortable版を使用する際に、インストールしたフォルダを指定する。特に指定しない場合、システムにインストールされたVapoursynthが使用される。

### --vpy-assume-script-dir
vpy reader使用時に、`.vpy` 内の相対パスをカレントディレクトリではなく、スクリプトファイルのあるディレクトリ基準で解決する。

### --process-codepage &lt;string&gt;  
- **パラメータ**  
  - utf8  
    プロセスの文字コードとしてUTF-8を使用する。(デフォルト)
    
  - os  
    プロセスの使用する文字コードをデフォルトのUTF-8から、OSで設定されている(SJIS等の)文字コードに切り替える。
    通常通りOSでSJISを使用している場合に、SJISのAvisynthスクリプトを読み込ませる際に必要。
  
    プロセスの文字コードをUTF-8からOSのデフォルトのものに変更するには、
    実行ファイルに埋め込まれているmanifestという情報を変更する必要がある。
    このオプションを指定すると自動的に実行ファイルをコピーしてmanifestを書き換えた一時的な実行ファイルを作成し、
    それを実行するようになっている。

### --task-perf-monitor

  各タスクの所要時間を計測し、エンコード後にログ出力を行う。

### --opencl-task-threads &lt;auto|int&gt;
OpenCLタスクのスレッドモードを指定する。

  - auto ... IceLake以降、またはHEVC FFエンコード対応GPUでは2、それ以外では0を選択する (デフォルト)
  - 0 ... 従来のシングルスレッド経路
  - 2 ... acquire + release ワーカー

acquire/releaseワーカーは`--thread-affinity cltask=...`、`--thread-priority cltask=...`、`--thread-throttling cltask=...`で制御できる。デフォルトはそれぞれ`all`、`normal`、`on`。優先度と電力効率の設定はWindowsのみ有効。

### --cl-perf-dump &lt;dir&gt;
OpenCL kernel performance dumpを指定したディレクトリに出力し、エンコード後に`report.html`を自動生成する。

また、report生成には`python`が必要。デフォルトではWindowsでは`py.exe`、必要に応じて`python.exe`を使用し、Linuxでは`python3`を使用する。使用するpythonは[--python](#--python-string)で別途指定可能。

`ocloc`があると逆アセンブルを表示可能(必須ではない)。`ocloc`はIntel oneAPIをインストールすると含まれており、典型的には `C:\Program Files (x86)\Intel\oneAPI\<version>\bin\ocloc.exe` などにある。`ocloc`の実行ファイルパスは[--ocloc-path](#--ocloc-path-path)で指定できる。

![report](data/qsvencc_cl_perf_dir_20260522_s.webp)

### --cl-perf-timeline [&lt;float&gt;]
[--cl-perf-dump](#--cl-perf-dump-dir)と併用し、OpenCLコマンドのtimelineデータを収集して`timeline.html`を生成する。

エンコード開始から指定秒数の間、個々のkernel起動やメモリ転送コマンドのhost側発行タイミングとdevice側実行タイミングを記録する。host-device間のclock correlationは`clGetDeviceAndHostTimer` (OpenCL 2.1)による2点calibrationで補正される。

値を省略した場合のデフォルトは10秒。負の値を指定すると時間制限なしで全イベントを収集する(大量のメモリを消費する場合がある)。

```
例: 先頭5秒間のtimelineを収集
--cl-perf-dump perf_out --cl-perf-timeline 5

例: デフォルト10秒間で収集
--cl-perf-dump perf_out --cl-perf-timeline
```

![timeline](data/qsvencc_cl_perf_timeline_20260531.png)

生成される`timeline.html`はズーム/パン/ホバーによる詳細表示が可能(マウスホイール/ドラッグ)。host thread別レーンとdevice queue別レーンの2セクション構成で、同一イベントのhost/device対応をseq番号で紐づけてハイライト表示する。

### --ocloc-path &lt;path&gt;
[--cl-perf-dump](#--cl-perf-dump-dir)と併用し、cl_perf aggregateに渡すocloc実行ファイルパスを指定する。

### --python &lt;string&gt;
[--perf-monitor](#--perf-monitor-stringstring)のplot表示、および[--cl-perf-dump](#--cl-perf-dump-dir)のreport生成に使用するPython実行ファイルパスを指定する。

指定のない場合、Windowsでは`py.exe`、必要に応じて`python.exe`を使用し、Linuxでは`python3`を使用する。

### --perf-monitor [&lt;string&gt;[,&lt;string&gt;]...]
エンコーダのパフォーマンス情報を出力する。パラメータとして出力したい情報名を下記から選択できる。デフォルトはall (すべての情報)。

- 情報名
  ```
   all          ... monitor all info
   cpu_total    ... cpu total usage (%)
   cpu_kernel   ... cpu kernel usage (%)
   cpu_main     ... cpu main thread usage (%)
   cpu_enc      ... cpu encode thread usage (%)
   cpu_in       ... cpu input thread usage (%)
   cpu_out      ... cpu output thread usage (%)
   cpu_aud_proc ... cpu aud proc thread usage (%)
   cpu_aud_enc  ... cpu aud enc thread usage (%)
   cpu          ... monitor all cpu info
   gpu_load    ... gpu usage (%)
   gpu_clock   ... gpu avg clock
   vee_load    ... gpu video encoder usage (%)
   gpu         ... monitor all gpu info
   queue       ... queue usage
   mem_private ... private memory (MB)
   mem_virtual ... virtual memory (MB)
   mem         ... monitor all memory info
   io_read     ... io read  (MB/s)
   io_write    ... io write (MB/s)
   io          ... monitor all io info
   fps         ... encode speed (fps)
   fps_avg     ... encode avg. speed (fps)
   bitrate     ... encode bitrate (kbps)
   bitrate_avg ... encode avg. bitrate (kbps)
   frame_out   ... written_frames
  ```

### --perf-monitor-interval &lt;int&gt;
[--perf-monitor](#--perf-monitor-stringstring)でパフォーマンス測定を行う時間間隔をms単位で指定する(50以上)。デフォルトは 500。
