// -----------------------------------------------------------------------------------------
// QSVEnc by rigaya
// -----------------------------------------------------------------------------------------
// The MIT License
//
// Copyright (c) 2011-2016 rigaya
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
// --------------------------------------------------------------------------------------------

#include <array>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <cassert>
#include <fstream>
#include <future>
#include <sstream>
#include <filesystem>
#include <iomanip>
#include <set>
#include <vector>
#include <numeric>
#include <algorithm>
#include <ctime>
#include "rgy_osdep.h"
#include "rgy_filesystem.h"
#if defined(_WIN32) || defined(_WIN64)
#include <shellapi.h>
#endif

#include "qsv_pipeline.h"
#include "qsv_cmd.h"
#include "rgy_cmd_selftest.h"
#include "convert_csp_selftest.h"
#include "rgy_filter_crop_selftest.h"
#include "rgy_help_selftest_cases.h"
#include "qsv_help_codegen_cases.h"
#include "rgy_preview_server.h"
#include "rgy_preview_history.h"
#include "mfxdispatcher.h"
#include "qsv_prm.h"
#include "qsv_query.h"
#include "rgy_version.h"
#if ENABLE_PROBE_BUILD
#include "rgy_probe_cli.h"
#include "rgy_rev.h"
#endif
#include "rgy_avutil.h"
#include "rgy_codepage.h"
#include "rgy_resource.h"
#include "rgy_env.h"
#include "rgy_opencl.h"
#include "rgy_opencl_perf.h"

#if ENABLE_AVSW_READER
extern "C" {
#include <libavutil/channel_layout.h>
}
#endif

#if defined(_WIN32) || defined(_WIN64)
static bool check_locale_is_ja() {
    const WORD LangID_ja_JP = MAKELANGID(LANG_JAPANESE, SUBLANG_JAPANESE_JAPAN);
    return GetUserDefaultLangID() == LangID_ja_JP;
}
#endif //#if defined(_WIN32) || defined(_WIN64)

static void show_version() {
    _ftprintf(stdout, _T("%s"), GetQSVEncVersion().c_str());
}

static void show_help() {
    _ftprintf(stdout, _T("%s\n"), encoder_help().c_str());
}

static void show_option_list() {
    show_version();

    std::vector<std::string> optList;
    for (const auto &optHelp : createOptionList()) {
        optList.push_back(optHelp.first);
    }
    std::sort(optList.begin(), optList.end());

    _ftprintf(stdout, _T("Option List:\n"));
    for (const auto &optHelp : optList) {
        _ftprintf(stdout, _T("--%s\n"), char_to_tstring(optHelp).c_str());
    }
}

static int writeFeatureList(tstring filename, const QSVDeviceNum deviceNum, bool for_auo, RGYParamLogLevel& loglevel, bool parallel, FeatureListStrType type = FEATURE_LIST_STR_TYPE_UNKNOWN) {
    auto log = std::make_shared<RGYLog>(nullptr, loglevel);
    static const tstring header = _T(R"(
<!DOCTYPE html>
<html lang = "ja">
<head>
<meta charset = "UTF-8">
<title>QSVEncC Check Features</title>
<style type=text/css>
   body {
        font-family: "Segoe UI","Meiryo UI", "ＭＳ ゴシック", sans-serif;
        background: #eeeeee;
        margin: 0px 20px 20px;
        padding: 0px;
        color: #223377;
   }
   div.page_top {
       background-color: #ffffff;
       border: 1px solid #aaaaaa;
       padding: 15px;
   }
   div.table_block {
       margin: 0px;
       padding: 0px;
   }
   p.table_block {
       margin: 0px;
       padding: 0px;
   }
   h1 {
       text-shadow: 0 0 6px #ccc;
       color: #CEF6F5;
       background: #0B173B;
       background: -moz-linear-gradient(top,  #0b173b 0%, #2167b2 50%, #155287 52%, #2d7d91 100%);
       background: -webkit-linear-gradient(top,  #0b173b 0%,#2167b2 50%,#155287 52%,#2d7d91 100%);
       background: -ms-linear-gradient(top,  #0b173b 0%,#2167b2 50%,#155287 52%,#2d7d91 100%);
       background: linear-gradient(to bottom,  #0b173b 0%,#2167b2 50%,#155287 52%,#2d7d91 100%);
       border-collapse: collapse;
       border: 0px;
       margin: 0px;
       padding: 10px;
       border-spacing: 0px;
       font-family: "Segoe UI", "Meiryo UI", "ＭＳ ゴシック", sans-serif;
   }
    a.table_block:link {
        color: #7991F1;
        font-size: small;
    }
    a.table_block:visited {
        color: #7991F1;
        font-size: small;
    }
    a.vpp_table_block:link {
        color: #223377;
    }
    a.cpp_table_block:visited {
        color: #223377;
    }
    hr {
        margin: 4px;
        padding: 0px;
    }
    li {
        padding: 5px 4px;
    }
    img {
        padding: 4px 0px;
    }
    table.simpleBlue {
        background-color: #ff9951;
        border-collapse: collapse;
        border: 0px;
        border-spacing: 0px;
        margin: 5px;
    }
    table.simpleBlue th,
    table.simpleBlue td {
        background-color: #ffffff;
        padding: 2px 10px;
        border: 1px solid #81BEF7;
        color: #223377;
        margin: 5px;
        text-align: center;
        font-size: small;
        font-family: "Segoe UI","Meiryo UI","ＭＳ ゴシック",sans-serif;
    }
    table.simpleOrange {
        background-color: #ff9951;
        border-collapse: collapse;
        border: 0px;
        border-spacing: 0px;
    }
    table.simpleOrange th,
    table.simpleOrange td {
        background-color: #ffffff;
        padding: 2px 10px;
        border: 1px solid #ff9951;
        color: #223377;
        margin: 10px;
        font-size: small;
        font-family: "Segoe UI","Meiryo UI","ＭＳ ゴシック",sans-serif;
    }
    table.simpleOrange td.ok {
        background-color: #A9F5A9;
        border: 1px solid #ff9951;
        tex-align: center;
        color: #223377;
        font-size: small;
    }
    table.simpleOrange td.fail {
        background-color: #F5A9A9;
        border: 1px solid #ff9951;
        tex-align: center;
        color: #223377;
        font-size: small;
    }
</style>
<script type="text/javascript">
<!--
function showTable(idno) {
    tc = ('TableClose' + (idno));
    to = ('TableOpen' + (idno));
    if( document.getElementById(tc).style.display == "none" ) {
        document.getElementById(tc).style.display = "block";
        document.getElementById(to).style.display = "none";
    } else {
        document.getElementById(tc).style.display = "none";
        document.getElementById(to).style.display = "block";
    }
}
//-->
</script>
</head>
<body>
)");

    uint32_t codepage = CP_THREAD_ACP;
    if (type == FEATURE_LIST_STR_TYPE_UNKNOWN) {
        if (check_ext(filename.c_str(), { ".html", ".htm" })) {
            type = FEATURE_LIST_STR_TYPE_HTML;
        } else if (check_ext(filename.c_str(), { ".csv" })) {
            type = FEATURE_LIST_STR_TYPE_CSV;
        } else {
            type = FEATURE_LIST_STR_TYPE_TXT;
        }
    }
    if (filename.length() == 0 && type == FEATURE_LIST_STR_TYPE_HTML) {
        filename = _T("qsv_check.html");
    }

    bool bUseJapanese = false;
    if (type == FEATURE_LIST_STR_TYPE_HTML) {
        codepage = CP_UTF8;
#if defined(_WIN32) || defined(_WIN64)
        bUseJapanese = check_locale_is_ja();
#endif
    }

    FILE *fp = stdout;
    if (filename.length()) {
        if (_tfopen_s(&fp, filename.c_str(), _T("w"))) {
            return 1;
        }
    }

    auto print_tstring = [&](tstring str, bool html_replace, tstring html_block_begin = _T(""), tstring html_block_end = _T("")) {
        if (type == FEATURE_LIST_STR_TYPE_TXT) {
            _ftprintf(fp, _T("%s"), str.c_str());
        } else if (type == FEATURE_LIST_STR_TYPE_CSV) {
            fprintf(fp, "%s", tchar_to_string(str, codepage).c_str());
        } else {
            if (html_replace) {
                str = str_replace(str, _T("<"),  _T("&lt;"));
                str = str_replace(str, _T(">"),  _T("&gt;"));
                str = str_replace(str, _T("\n"), _T("<br>\n"));
            }
            fprintf(fp, "%s%s%s", tchar_to_string(html_block_begin).c_str(), tchar_to_string(str, codepage).c_str(), tchar_to_string(html_block_end).c_str());
        }
    };

    _ftprintf(stderr, _T("%s...\n"), (bUseJapanese) ? _T("QSVの情報を取得しています") : _T("Checking for QSV"));

    if (type == FEATURE_LIST_STR_TYPE_HTML) {
        print_tstring(header, false);
        print_tstring(_T("<h1>QSVEncC ") + tstring((bUseJapanese) ? _T("情報") : _T("Check Features")) + _T("</h1>\n<div class=page_top>\n"), false);
    }
    print_tstring(GetQSVEncVersion(), true, _T("<span style=font-size:small>"), _T("</span>"));

    if (type == FEATURE_LIST_STR_TYPE_HTML) {
        print_tstring(_T("<hr>\n"), false);
    }
    tstring environmentInfo = getEnviromentInfo((int)deviceNum);
    if (type == FEATURE_LIST_STR_TYPE_HTML) {
        environmentInfo = str_replace(environmentInfo, _T("Environment Info\n"), _T(""));
    }
    print_tstring(environmentInfo + ((type == FEATURE_LIST_STR_TYPE_HTML) ? _T("") : _T("\n")), true, _T("<span style=font-size:small>"), _T("</span>"));
    bool bOSSupportsQSV = true;
#if defined(_WIN32) || defined(_WIN64)
    OSVERSIONINFOEXW osver;
    tstring osversion = getOSVersion(&osver);
    bOSSupportsQSV &= osver.dwPlatformId == VER_PLATFORM_WIN32_NT;
    bOSSupportsQSV &= (osver.dwMajorVersion >= 7 || osver.dwMajorVersion == 6 && osver.dwMinorVersion >= 1);
    bOSSupportsQSV &= osver.wProductType == VER_NT_WORKSTATION;
#else
    tstring osversion = getOSVersion();
#endif

    mfxVersion test = { 0, 1 };
    for (int impl_type = 0; impl_type < 1; impl_type++) {
        if (type == FEATURE_LIST_STR_TYPE_HTML) {
            print_tstring(_T("<hr>\n"), false);
        }
        mfxVersion lib = (impl_type) ? get_mfx_libsw_version() : get_mfx_libhw_version(deviceNum, loglevel);
        const TCHAR *impl_str = (impl_type) ?  _T("Software") : _T("Hardware");
        if (!check_lib_version(lib, test)) {
            if (impl_type == 0) {
                if (type == FEATURE_LIST_STR_TYPE_HTML) {
                    print_tstring((bUseJapanese) ? _T("<b>QSVが使用できません。</b>") : _T("<b>QSV unavailable.</b>"), false);
                    char buffer[1024] = { 0 };
                    getCPUName(buffer, _countof(buffer));
                    tstring cpuname = char_to_tstring(buffer);
                    cpuname = cpuname.substr(cpuname.find(_T("Intel ")) + _tcslen(_T("Intel ")));
                    cpuname = cpuname.substr(0, cpuname.find(_T(" @")));
                    cpuname = str_replace(cpuname, _T("Core2"), _T("Core 2"));

                    if (bUseJapanese) {
                        print_tstring(_T("以下の項目を確認してみてください。"), true);
                        print_tstring(_T("<ol>\n"), false);
                        if (!bOSSupportsQSV) {
                            print_tstring(tstring(_T("<li>お使いのOS (") + osversion + _T(")はQSVに対応していません。<br>")
                                _T("QSVに対応しているOSはWindows7 / Windows8 / Windows8.1 / Windows10 のいずれかです。<br></li><br>\n")), false);
                        } else {
                            print_tstring(tstring(_T("<li>お使いのCPU (") + cpuname + _T(")がQSVに対応しているか、確認してみてください。<br>\n")
                                _T("<a target=\"_blank\" href=\"http://ark.intel.com/ja/search?q=") + cpuname + _T("\">こちらのリンク</a>から") +
                                _T("「グラフィックスの仕様」のところの「インテル クイック・シンク・ビデオ」が「Yes」になっているかで確認できます。<br>\n")), false);
                            print_tstring(tstring(_T("<li>QSV利用に必要なIntel GPUがPCで認識されているか確認してください。<br>\n")
                                _T("同梱の「デバイスマネージャを開く」をダブルクリックし、<br>\n")
                                _T("デバイスマネージャの画面の「ディスプレイアダプタ」をクリックして")
                                _T("「Intel HD Graphics ～～」などとIntelのGPUが表示されていれば問題ありません。<br>\n")
                                _T("Intel GPU以外にGPUが搭載されている場合、ここでIntel GPUが表示されない場合があります。\n")
                                _T("この場合、BIOS(UEFI)の「CPU Graphics Multi-Monitor」を有効(Enable)にする必要があります。<br>\n")), false);
                            print_tstring(tstring(_T("<li>Intel GPUのドライバがWindows Update経由でインストールされた場合など、Intel ドライバのインストールが不完全な場合に正しく動作しないことがあります。<br>\n")
                                _T("<a target=\"_blank\" href=\"https://downloadcenter.intel.com/ja/search?keyword=") + cpuname + tstring(_T("\">こちらのリンク</a>から")) +
                                getOSVersion() + _T(" ") + tstring(rgy_is_64bit_os() ? _T("64bit") : _T("32bit")) + _T("用のドライバをダウンロードし、インストールしてみて下さい。<br>\n")), false);
                            print_tstring(_T("</ol>\n"), false);
                            print_tstring(_T("<hr><br><br>\n"), false);
                            print_tstring(_T("導入方法等については、<a target=\"_blank\" href=\"http://rigaya34589.blog135.fc2.com/blog-entry-704.html\">こちら</a>もご覧ください。<br>\n"), false);
                            print_tstring(_T("<br><br><hr>\n"), false);
                        }
                    } else {
                        print_tstring(_T(" Please check the items below."), true);
                        print_tstring(_T("<ol>\n"), false);
                        if (!bOSSupportsQSV) {
                            print_tstring(tstring(_T("<li>Your OS (") + osversion + _T(")does not support QSV.<br>")
                                _T("QSV is supported on Windows7 / Windows8 / Windows8.1 / Windows10.<br></li><br>\n")), false);
                        } else {
                            print_tstring(tstring(_T("<li>Please check wether your CPU (") + cpuname + _T(") supports QSV.<br>\n")
                                _T("<a target=\"_blank\" href=\"http://ark.intel.com/search?q=") + cpuname + _T("\">Check from here</a>") +
                                _T(" whether \"Intel Quick Sync Video\" in \"Graphics Specifications\" says \"Yes\".<br>\n")), false);
                            print_tstring(tstring(_T("<li>Please check for device manager if Intel GPU is recognized under \"Display Adapter\".<br>\n")
                                _T("If you have discrete GPU on your PC, Intel GPU might not be shown.\n")
                                _T("For that case, you need yto enable \"CPU Graphics Multi-Monitor\" in your BIOS(UEFI).<br>\n")), false);
                            print_tstring(tstring(_T("<li>Sometimes Intel GPU driver is not installed properlly, especially when it is installed from Windows Update.<br>\n")
                                _T("Please install Intel GPU driver for") + getOSVersion() + _T(" ") + tstring(rgy_is_64bit_os() ? _T("64bit") : _T("32bit")) + _T(" ")
                                _T("<a target=\"_blank\" href=\"https://downloadcenter.intel.com/search?keyword=") + cpuname + tstring(_T("\">from here</a>")) +
                                _T(" and reinstall the driver.<br>\n")), false);
                            print_tstring(_T("</ol>\n"), false);
                        }
                    }
                } else {
                    print_tstring(_T("QSV unavailable.\n"), false);
                }
            } else {
                print_tstring(strsprintf(_T("Media SDK %s unavailable.\n"), impl_str), true);
            }
        } else {
            const auto codec_feature_list = (for_auo) ? MakeFeatureListStr(deviceNum, type, make_vector(CODEC_LIST_AUO), log, parallel) : MakeFeatureListStr(deviceNum, type, log, parallel);
            if (codec_feature_list.size() == 0) {
                if (type == FEATURE_LIST_STR_TYPE_HTML) {
                    print_tstring((bUseJapanese) ? _T("<b>QSVが使用できません。</b><br>") : _T("<b>QSV unavailable.</b><br>"), false);

                    char buffer[1024] = { 0 };
                    getCPUName(buffer, _countof(buffer));
                    tstring cpuname = char_to_tstring(buffer);
                    cpuname = cpuname.substr(cpuname.find(_T("Intel ")) + _tcslen(_T("Intel ")));
                    cpuname = cpuname.substr(0, cpuname.find(_T(" @")));

                    if (bUseJapanese) {
                        print_tstring(_T("以下の項目を確認してみてください。\n"), true);
                        print_tstring(_T("<ul>\n"), false);
                        print_tstring(tstring(_T("<li>Windows Update経由でインストールされた場合など、Intel ドライバのインストールが不完全な場合に正しく動作しないことがあります。<br>")
                            _T("<a target=\"_blank\" href=\"https://downloadcenter.intel.com/ja/search?keyword=") + cpuname + tstring(_T("\">こちら</a>から")) +
                            getOSVersion() + _T(" ") + tstring(rgy_is_64bit_os() ? _T("64bit") : _T("32bit")) + _T("用のドライバをダウンロードし、インストールしてみて下さい。</li>\n")), false);
                        print_tstring(_T("</ul>\n"), false);
                    }
                } else {
                    print_tstring(strsprintf(_T("Media SDK %s unavailable.\n"), impl_str), true);
                }
            } else {
                if (type == FEATURE_LIST_STR_TYPE_HTML) {
                    if (bUseJapanese) {
                        print_tstring(_T("<a target=\"_blank\" href=\"http://rigaya34589.blog135.fc2.com/blog-entry-337.html\">オプション一覧</a><br>\n"), false);
                        print_tstring(_T("<a target=\"_blank\" href=\"http://rigaya34589.blog135.fc2.com/blog-entry-704.html\">導入方法等について</a><br>\n"), false);
                        print_tstring(_T("<hr>\n"), false);
                    }
                    print_tstring((bUseJapanese) ? _T("<b>QSVが使用できます。</b><br>") : _T("<b>QSV available.</b><br>"), false);
                }
                print_tstring(strsprintf((bUseJapanese) ? _T("使用可能なMediaSDK: ") : _T("Media SDK Version: ")), false);
                print_tstring(strsprintf(_T("%s API v%d.%02d\n\n"), impl_str, lib.Major, lib.Minor), true);
                auto codecHeader = (bUseJapanese) ? _T("エンコードに使用可能なコーデックとオプション:\n") : _T("Supported Enc features:\n");
                if (type == FEATURE_LIST_STR_TYPE_HTML) {
                    print_tstring(tstring(codecHeader) + _T("<br>"), false);
                } else {
                    print_tstring(codecHeader, false);
                }
                uint32_t i = 0;
                for (; i < codec_feature_list.size(); i++) {
                    auto codec_feature = codec_feature_list[i].second;
                    if (type == FEATURE_LIST_STR_TYPE_HTML) {
                        auto codec_name = codec_feature.substr(0, codec_feature.find_first_of('\n'));
                        codec_feature = codec_feature.substr(codec_feature.find_first_of('\n'));
                        if (bUseJapanese) {
                            codec_name = str_replace(codec_name, _T("Codec"), _T("コーデック"));
                        }
                        tstring optionHeader = (bUseJapanese) ? _T("利用可能なオプション") : _T("Available Options");
                        tstring str = codec_name;
                        str += strsprintf(_T("<div class=table_block id=\"TableOpen%d\">\n"), i);
                        str += _T("<p class=table_block>\n");
                        str += strsprintf(_T("<a class=table_block href=\"#\" title=\"%s▼\" onclick=\"showTable(%d);return false;\">%s▼</a>"), optionHeader.c_str(), i, optionHeader.c_str());
                        str += _T("</p>\n");
                        str += _T("</div>\n");
                        str += strsprintf(_T("<div class=table_block id=\"TableClose%d\" style=\"display: none\">\n"), i);
                        str += _T("<p class=table_block>\n");
                        str += strsprintf(_T("<a class=table_block href=\"#\" title=\"%s▲\" onclick=\"showTable(%d);return false;\">%s▲</a>\n"), optionHeader.c_str(), i, optionHeader.c_str());
                        str += _T("</p>\n");
                        str += codec_feature;
                        str += _T("</div><br>\n");
                        print_tstring(str, false);
                    } else {
                        print_tstring(strsprintf(_T("%s\n\n"), codec_feature.c_str()), false);
                    }
                }
                if (!for_auo) {
                    const auto vppHeader = tstring((bUseJapanese) ? _T("利用可能なVPP") : _T("Supported Vpp features:\n"));
                    const auto vppFeatures = MakeVppFeatureStr(deviceNum, type, log);
                    if (type == FEATURE_LIST_STR_TYPE_HTML) {
                        tstring str;
                        str += strsprintf(_T("<div class=table_block id=\"TableOpen%d\">\n"), i);
                        str += _T("<p class=table_block>\n");
                        str += strsprintf(_T("<a class=vpp_table_block href=\"#\" title=\"%s▼\" onclick=\"showTable(%d);return false;\">%s▼</a>"), vppHeader.c_str(), i, vppHeader.c_str());
                        str += _T("</p>\n");
                        str += _T("</div>\n");
                        str += strsprintf(_T("<div class=table_block id=\"TableClose%d\" style=\"display: none\">\n"), i);
                        str += _T("<p class=table_block>\n");
                        str += strsprintf(_T("<a class=vpp_table_block href=\"#\" title=\"%s▲\" onclick=\"showTable(%d);return false;\">%s▲</a>\n"), vppHeader.c_str(), i, vppHeader.c_str());
                        str += _T("</p>\n");
                        str += vppFeatures;
                        str += _T("</div><br>\n");
                        print_tstring(str, false);
                    } else {
                        print_tstring(vppHeader + _T("\n"), true);
                        print_tstring(strsprintf(_T("%s\n\n"), vppFeatures.c_str()), false);
                    }
                    i++;

                    const auto decHeader = tstring((bUseJapanese) ? _T("利用可能なHWデコーダ") : _T("Supported Decode features:\n"));
                    const auto decFeatures = MakeDecFeatureStr(deviceNum, type, log);
                    if (type == FEATURE_LIST_STR_TYPE_HTML) {
                        tstring str;
                        str += strsprintf(_T("<div class=table_block id=\"TableOpen%d\">\n"), i);
                        str += _T("<p class=table_block>\n");
                        str += strsprintf(_T("<a class=dec_table_block href=\"#\" title=\"%s▼\" onclick=\"showTable(%d);return false;\">%s▼</a>"), decHeader.c_str(), i, decHeader.c_str());
                        str += _T("</p>\n");
                        str += _T("</div>\n");
                        str += strsprintf(_T("<div class=table_block id=\"TableClose%d\" style=\"display: none\">\n"), i);
                        str += _T("<p class=table_block>\n");
                        str += strsprintf(_T("<a class=dec_table_block href=\"#\" title=\"%s▲\" onclick=\"showTable(%d);return false;\">%s▲</a>\n"), decHeader.c_str(), i, decHeader.c_str());
                        str += _T("</p>\n");
                        str += decFeatures;
                        str += _T("</div><br>\n");
                        print_tstring(str, false);
                    } else {
                        print_tstring(decHeader + _T("\n"), true);
                        print_tstring(strsprintf(_T("%s\n\n"), decFeatures.c_str()), false);
                    }
                }
            }
        }
    }
    if (type == FEATURE_LIST_STR_TYPE_HTML) {
        print_tstring(_T("</div>\n</body>\n</html>"), false);
    }
    if (filename.length() && fp) {
        fclose(fp);
#if defined(_WIN32) || defined(_WIN64)
        TCHAR exePath[1024] = { 0 };
        if (32 <= (size_t)FindExecutable(filename.c_str(), nullptr, exePath) && _tcslen(exePath) && rgy_file_exists(exePath)) {
            ShellExecute(NULL, _T("open"), filename.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        }
#endif //#if defined(_WIN32) || defined(_WIN64)
    }
    return 0;
}

int ParseDeviceOption(const TCHAR *option_name, const TCHAR *arg1, QSVDeviceNum& deviceNum) {
    if (0 == _tcscmp(option_name, _T("device"))) {
        if (arg1[0] != _T('-')) {
            int value = 0;
            if (PARSE_ERROR_FLAG != (value = get_value_from_chr(list_qsv_device, arg1))) {
                deviceNum = (QSVDeviceNum)value;
            } else {
                print_cmd_error_invalid_value(option_name, arg1, list_qsv_device);
                return 1;
            }
        }
        return 0;
    }
    return 0;
}

#if ENABLE_VAAPI
static int printVAInfo(const TCHAR *option_name, const TCHAR *arg1, QSVDeviceNum deviceNum, const RGYParamLogLevel& loglevel) {
    const auto devices = getDeviceListVA(deviceNum, false, std::make_shared<RGYLog>(nullptr, loglevel));
    if (devices.empty()) {
        _ftprintf(stderr, _T("Error: VA-API (hw encoding) unavailable\n"));
        return -1;
    }
    const bool features = _tcscmp(option_name, _T("check-features")) == 0;
    const bool hw = _tcscmp(option_name, _T("check-hw")) == 0 || _tcscmp(option_name, _T("hw-check")) == 0;
    tstring text;
    bool available = false;
    for (const auto& dev : devices) {
        text += strsprintf(_T("device #%d: %s (%s)\n"), (int)dev->deviceNum(), dev->name().c_str(), dev->va()->info().renderNode.c_str());
        if (features || hw) {
            for (const auto codec : { RGY_CODEC_H264, RGY_CODEC_HEVC, RGY_CODEC_AV1, RGY_CODEC_VP9 }) {
                const auto& caps = dev->va()->encCaps(codec);
                available |= caps.available;
                if (features) {
                    text += CodecToStr(codec) + _T(" encode features\n") + dev->va()->capsString(codec) + _T("\n\n");
                } else if (caps.available) {
                    text += CodecToStr(codec) + _T("\n");
                }
            }
            if (features) {
                text += _T("Decode features:\n");
                for (const auto& dec : HW_DECODE_LIST) {
                    text += CodecToStr(dec.rgy_codec) + _T(" decode features\n") + dev->va()->decCapsString(dec.rgy_codec) + _T("\n\n");
                }
            }
        }
    }
    if (hw) {
        text = (available ? _T("Success: VA-API (hw encoding) available\n") : _T("Error: VA-API (hw encoding) unavailable\n")) + text;
    }
    FILE *fp = stdout;
    if (features && arg1[0] != _T('\0') && arg1[0] != _T('-')) {
        fp = _tfopen(arg1, _T("w"));
        if (!fp) {
            _ftprintf(stderr, _T("Failed to open feature output: %s\n"), arg1);
            return -1;
        }
    }
    _ftprintf(fp, _T("%s"), text.c_str());
    if (fp != stdout) fclose(fp);
    return hw && !available ? -1 : 1;
}
#endif

#if defined(__linux__) && ENABLE_VAAPI
static int printAutoDevices() {
    struct Device {
        tstring name;
        bool qsv = false;
        bool va = false;
    };
    std::map<QSVDeviceNum, Device> devices;
    auto log = std::make_shared<RGYLog>(nullptr, RGY_LOG_QUIET);
    const auto disabled = std::getenv("QSVENC_VPL_DISABLE");
    std::string environment;
    if (!(disabled && std::strcmp(disabled, "1") == 0)
        && qsvVPLRuntimeAvailable(QSVDeviceNum::AUTO, nullptr, log.get(), environment)) {
        for (const auto& dev : getDeviceList(QSVDeviceNum::AUTO, true, RGYParamInitVulkan::Disable,
            VA_MEMORY, MFXVideoSession2Params(), nullptr, log)) {
            auto& device = devices[dev->deviceNum()];
            device.qsv = true;
            if (dev->devInfo()) device.name = dev->name();
            if (device.name.empty() && dev->hwdev()) device.name = dev->hwdev()->GetName();
        }
    }
    // VA側はVPLのPCI情報に合わせて採番済み。欠番を詰めず、-dと同じ番号でまとめる。
    for (const auto& dev : getDeviceListVA(QSVDeviceNum::AUTO, true, log)) {
        auto& device = devices[dev->deviceNum()];
        device.va = true;
        if (dev->devInfo() && !dev->devInfo()->name.empty()) {
            device.name = str_replace(str_replace(dev->devInfo()->name, "(R)", ""), "(TM)", "");
        }
        if (device.name.empty()) device.name = dev->name();
    }
    for (const auto& [id, device] : devices) {
        const auto backend = device.qsv ? (device.va ? "QSV/VAAPI" : "QSV") : "VAAPI";
        _ftprintf(stdout, _T("Device #%d: %s [%s]\n"), (int)id, device.name.empty() ? "Intel GPU" : device.name.c_str(), backend);
    }
    return devices.empty() ? -1 : 1;
}
#endif

int parse_print_options(const TCHAR *option_name, const TCHAR *arg1, const QSVDeviceNum deviceNum, RGYParamLogLevel& loglevel, [[maybe_unused]] QSVBackend backend) {

#if ENABLE_VAAPI
    if (backend == QSVBackend::VAAPI
        && (_tcscmp(option_name, _T("check-hw")) == 0 || _tcscmp(option_name, _T("hw-check")) == 0
            || _tcscmp(option_name, _T("check-features")) == 0 || _tcscmp(option_name, _T("check-device")) == 0)) {
        return printVAInfo(option_name, arg1, deviceNum, loglevel);
    }
#endif
    // process multi-character options
    if (0 == _tcscmp(option_name, _T("help"))) {
        show_version();
        show_help();
        return 1;
    }
    if (0 == _tcscmp(option_name, _T("version"))) {
        show_version();
        return 1;
    }
    if (IS_OPTION("option-list")) {
        show_option_list();
        return 1;
    }
    if (0 == _tcscmp(option_name, _T("check-environment"))) {
        show_version();
        _ftprintf(stdout, _T("%s"), getEnviromentInfo((int)deviceNum).c_str());
        return 1;
    }
    if (0 == _tcscmp(option_name, _T("check-environment-auo"))) {
        show_version();
        _ftprintf(stdout, _T("%s"), getEnviromentInfo((int)deviceNum).c_str());
        mfxVersion lib = get_mfx_libhw_version(QSVDeviceNum::AUTO, loglevel);
        mfxVersion test = { 0, 1 };
        if (check_lib_version(lib, test)) {
            _ftprintf(stdout, _T("Media SDK Version: Hardware API v%d.%02d\n\n"), lib.Major, lib.Minor);
        }
        for (auto& str : getDeviceNameList()) {
            _ftprintf(stdout, _T("%s\n"), str.c_str());
        }
        return 1;
    }
    if (0 == _tcscmp(option_name, _T("check-csp"))) {
        return csp_selftest::run(arg1[0] == _T('-') ? _T("") : arg1);
    }
    if (0 == _tcscmp(option_name, _T("check-cropcsp"))) {
        return rgy_cropcsp_selftest_run(arg1[0] == _T('-') ? _T("") : arg1);
    }
    if (0 == _tcscmp(option_name, _T("check-cmd-parse"))) {
        // コマンドラインのパーサと生成の対応関係を自己診断する
        const tstring filter = (arg1[0] != _T('-')) ? arg1 : _T("");
        if (filter == _T("help-test")) return rgy_help_selftest_cases();
        if (filter == _T("help-codegen-test")) return rgy_help_codegen_cases();
        const bool helpMode = filter == _T("help") || filter.compare(0, 5, _T("help:")) == 0;
        RGYCmdSelfTest<sInputParams> selftest(
            [](sInputParams *prm, const std::vector<tstring>& args) {
                auto argv = rgy_cmd_selftest_argv(args);
                return parse_cmd(prm, argv.data(), (int)argv.size() - 1);
            },
            // help診断では無効な状態のパラメータも保存し、生成省略による偽の一致を避ける。
            [helpMode](const sInputParams *prm) { return gen_cmd(prm, helpMode); });
        // helpは書式と既定値を独立に検証し、既存の往復診断のフィルタ指定は維持する。
        if (filter == _T("help") || filter.compare(0, 5, _T("help:")) == 0) {
            return selftest.runHelpValidation(encoder_help(), filter == _T("help") ? tstring() : filter.substr(5));
        }
        if (filter == _T("metric")) {
#if ENABLE_VMAF && ENABLE_LIBVSHIP
            return selftest.runRoundTripCases({
                {
                    _T("VMAF: 無効化状態と保存パラメータ"),
                    { _T("--vmaf"), _T("enable=false,model=\"vmaf model.json\",threads=3,subsample=2,phone_model=true,enable_transform") },
                    true,
                    { _T("--vmaf"), _T("enable=false"), _T("model=\"vmaf model.json\""), _T("threads=3"), _T("subsample=2"), _T("phone_model=true"), _T("enable_transform=true") },
                    {}
                },
                {
                    _T("libvship: 有効時のパラメータ"),
                    { _T("--vship-ssimulacra2"), _T("--vship-butteraugli"), _T("Qnorm=3,intensity_multiplier=12.5"), _T("--vship-cvvdp"), _T("model=standard_4k,model_config_json=\"metric config.json\",resize=true") },
                    false,
                    { _T("--vship-ssimulacra2"), _T("--vship-butteraugli Qnorm=3"), _T("intensity_multiplier=12.5"), _T("--vship-cvvdp"), _T("model_config_json=\"metric config.json\""), _T("resize=true") },
                    {}
                },
                {
                    _T("VMAF/libvship: 既定パラメータでの有効化"),
                    { _T("--vmaf"), _T("--vship-butteraugli"), _T("--vship-cvvdp") },
                    false,
                    { _T("--vmaf"), _T("--vship-butteraugli"), _T("--vship-cvvdp") },
                    {}
                },
                {
                    _T("libvship: 全指標の無効化状態と保存パラメータ"),
                    { _T("--vship-ssimulacra2"), _T("--no-vship-ssimulacra2"), _T("--vship-butteraugli"), _T("Qnorm=3,intensity_multiplier=12.5"), _T("--no-vship-butteraugli"), _T("--vship-cvvdp"), _T("model_config_json=\"metric config.json\",resize=true"), _T("--no-vship-cvvdp") },
                    true,
                    { _T("--vship-butteraugli enable=false"), _T("Qnorm=3"), _T("intensity_multiplier=12.5"), _T("--vship-cvvdp enable=false"), _T("model_config_json=\"metric config.json\""), _T("resize=true") },
                    { _T("--vship-ssimulacra2") }
                }
            }, [](const sInputParams *prm, bool saveDisabledPrm) { return gen_cmd(prm, saveDisabledPrm); });
#else
            _ftprintf(stdout, _T("メトリクス往復テストにはVMAFとlibvshipの両方が必要です。\n"));
            return 1;
#endif
        }
        return selftest.run(filter);
    }
    if (0 == _tcscmp(option_name, _T("check-features"))) {
        tstring output = (arg1[0] != _T('-')) ? arg1 : _T("");
        writeFeatureList(output, deviceNum, false, loglevel, loglevel.get(RGY_LOGT_DEV) > RGY_LOG_DEBUG);
        return 1;
    }
    if (0 == _tcscmp(option_name, _T("check-features-auo"))) {
        writeFeatureList(_T(""), deviceNum, true, loglevel, loglevel.get(RGY_LOGT_DEV) > RGY_LOG_DEBUG);
        return 1;
    }
    if (0 == _tcscmp(option_name, _T("check-features-html"))) {
        tstring output = (arg1[0] != _T('-')) ? arg1 : _T("");
        writeFeatureList(output, deviceNum, false, loglevel, loglevel.get(RGY_LOGT_DEV) > RGY_LOG_DEBUG, FEATURE_LIST_STR_TYPE_HTML);
        return 1;
    }
    if (0 == _tcscmp(option_name, _T("check-hw"))
        || 0 == _tcscmp(option_name, _T("hw-check"))) //互換性のため
    {
        mfxVersion ver = { 0, 1 };
        if (check_lib_version(get_mfx_libhw_version(deviceNum, loglevel), ver) != 0) {
            tstring deviceName = (deviceNum == QSVDeviceNum::AUTO) ? _T("auto") : strsprintf(_T("%d"), (int)deviceNum);
            _ftprintf(stdout, _T("Success: QuickSyncVideo (hw encoding) available\n"));
            _ftprintf(stdout, _T("Supported Encode Codecs for device %s:\n"), deviceName.c_str());
            auto log = std::make_shared<RGYLog>(nullptr, loglevel);
            const auto encodeFeature = MakeFeatureListPerCodec(
                deviceNum, { MFX_RATECONTROL_CQP }, ENC_CODEC_LISTS, log, loglevel.get(RGY_LOGT_DEV) > RGY_LOG_DEBUG);
            for (auto& enc : encodeFeature) {
                if (enc.feature.count(MFX_RATECONTROL_CQP) > 0
                    && (enc.feature.at(MFX_RATECONTROL_CQP) & ENC_FEATURE_CURRENT_RC) != 0) {
                    _ftprintf(stdout, _T("%s %s\n"), CodecToStr(enc.codec).c_str(), enc.lowPwer ? _T("FF") : _T("PG"));
                }
            }
            return 1;
        } else {
            _ftprintf(stdout, _T("Error: QuickSyncVideo (hw encoding) unavailable\n"));
            return -1;
        }
    }
    if (0 == _tcscmp(option_name, _T("lib-check"))
        || 0 == _tcscmp(option_name, _T("check-lib"))) {
        mfxVersion test = { 0, 1 };
        mfxVersion hwlib = get_mfx_libhw_version(deviceNum, loglevel);
        mfxVersion swlib = get_mfx_libsw_version();
        show_version();
#ifdef _M_IX86
        const TCHAR *dll_platform = _T("32");
#else
        const TCHAR *dll_platform = _T("64");
#endif
        if (check_lib_version(hwlib, test)) {
            _ftprintf(stdout, _T("libmfxhw%s.dll : v%d.%02d\n"), dll_platform, hwlib.Major, hwlib.Minor);
            return 1;
        } else {
            _ftprintf(stdout, _T("libmfxhw%s.dll : ----\n"), dll_platform);
            return -1;
        }
    }
    if (0 == _tcscmp(option_name, _T("check-impl"))) {
        tstring str;
        const auto implCount = GetImplListStr(str);
        if (implCount > 0) {
            _ftprintf(stdout, _T("%s\n"), str.c_str());
            return 1;
        } else {
            _ftprintf(stdout, _T("Error: VPL impl unavailable!\n"));
            return -1;
        }
    }
    if (0 == _tcscmp(option_name, _T("check-clinfo"))) {
        tstring str = getOpenCLInfo(CL_DEVICE_TYPE_GPU);
        _ftprintf(stdout, _T("%s\n"), str.c_str());
        return 1;
    }
    if (0 == _tcscmp(option_name, _T("check-device"))) {
#if defined(__linux__) && ENABLE_VAAPI
        if (backend == QSVBackend::Auto) return printAutoDevices();
#endif
        auto devs = getDeviceNameList();
        if (devs.size() > 0) {
            for (auto& str : devs) {
                _ftprintf(stdout, _T("%s\n"), str.c_str());
            }
            return 1;
        } else {
            return -1;
        }
    }
#if ENABLE_AVSW_READER
    if (0 == _tcscmp(option_name, _T("check-avcodec-dll"))) {
        const auto ret = check_avcodec_dll();
        _ftprintf(stdout, _T("%s\n"), ret ? _T("yes") : _T("no"));
        if (!ret) {
            _ftprintf(stdout, _T("%s\n"), error_mes_avcodec_dll_not_found().c_str());
        }
        return ret ? 1 : -1;
    }
    if (0 == _tcscmp(option_name, _T("check-avversion"))) {
        _ftprintf(stdout, _T("%s\n"), getAVVersions().c_str());
        return 1;
    }
    if (0 == _tcscmp(option_name, _T("check-codecs"))) {
        _ftprintf(stdout, _T("Video\n"));
        _ftprintf(stdout, _T("%s\n"), getAVCodecs((RGYAVCodecType)(RGY_AVCODEC_DEC | RGY_AVCODEC_ENC), { AVMEDIA_TYPE_VIDEO }).c_str());
        _ftprintf(stdout, _T("\nAudio\n"));
        _ftprintf(stdout, _T("%s\n"), getAVCodecs((RGYAVCodecType)(RGY_AVCODEC_DEC | RGY_AVCODEC_ENC), { AVMEDIA_TYPE_AUDIO }).c_str());
        _ftprintf(stdout, _T("\nSbutitles\n"));
        _ftprintf(stdout, _T("%s\n"), getAVCodecs((RGYAVCodecType)(RGY_AVCODEC_DEC | RGY_AVCODEC_ENC), { AVMEDIA_TYPE_SUBTITLE }).c_str());
        _ftprintf(stdout, _T("\nData / Attachment\n"));
        _ftprintf(stdout, _T("%s\n"), getAVCodecs((RGYAVCodecType)(RGY_AVCODEC_DEC | RGY_AVCODEC_ENC), { AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_ATTACHMENT }).c_str());
        return 1;
    }
    if (0 == _tcscmp(option_name, _T("check-encoders"))) {
        _ftprintf(stdout, _T("Video\n"));
        _ftprintf(stdout, _T("%s\n"), getAVCodecs((RGYAVCodecType)(RGY_AVCODEC_ENC), { AVMEDIA_TYPE_VIDEO }).c_str());
        _ftprintf(stdout, _T("Audio\n"));
        _ftprintf(stdout, _T("%s\n"), getAVCodecs((RGYAVCodecType)(RGY_AVCODEC_ENC), { AVMEDIA_TYPE_AUDIO }).c_str());
        _ftprintf(stdout, _T("\nSbutitles\n"));
        _ftprintf(stdout, _T("%s\n"), getAVCodecs((RGYAVCodecType)(RGY_AVCODEC_ENC), { AVMEDIA_TYPE_SUBTITLE }).c_str());
        _ftprintf(stdout, _T("\nData / Attachment\n"));
        _ftprintf(stdout, _T("%s\n"), getAVCodecs((RGYAVCodecType)(RGY_AVCODEC_ENC), { AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_ATTACHMENT }).c_str());
        return 1;
    }
    if (0 == _tcscmp(option_name, _T("check-decoders"))) {
        _ftprintf(stdout, _T("Video\n"));
        _ftprintf(stdout, _T("%s\n"), getAVCodecs((RGYAVCodecType)(RGY_AVCODEC_DEC), { AVMEDIA_TYPE_VIDEO }).c_str());
        _ftprintf(stdout, _T("\nAudio\n"));
        _ftprintf(stdout, _T("%s\n"), getAVCodecs((RGYAVCodecType)(RGY_AVCODEC_DEC), { AVMEDIA_TYPE_AUDIO }).c_str());
        _ftprintf(stdout, _T("\nSbutitles\n"));
        _ftprintf(stdout, _T("%s\n"), getAVCodecs((RGYAVCodecType)(RGY_AVCODEC_DEC), { AVMEDIA_TYPE_SUBTITLE }).c_str());
        _ftprintf(stdout, _T("\nData / Attachment\n"));
        _ftprintf(stdout, _T("%s\n"), getAVCodecs((RGYAVCodecType)(RGY_AVCODEC_DEC), { AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_ATTACHMENT }).c_str());
        return 1;
    }
    if (0 == _tcscmp(option_name, _T("check-profiles"))) {
        auto list = getAudioPofileList(arg1);
        if (list.size() == 0) {
            _ftprintf(stdout, _T("Failed to find codec name \"%s\"\n"), arg1);
        } else {
            _ftprintf(stdout, _T("profile name for \"%s\"\n"), arg1);
            for (const auto& name : list) {
                _ftprintf(stdout, _T("  %s\n"), name.c_str());
            }
        }
        return 1;
    }
    if (0 == _tcscmp(option_name, _T("check-protocols"))) {
        _ftprintf(stdout, _T("%s\n"), getAVProtocols().c_str());
        return 1;
    }
    if (0 == _tcscmp(option_name, _T("check-avdevices"))) {
        _ftprintf(stdout, _T("%s\n"), getAVDevices().c_str());
        return 1;
    }
    if (0 == _tcscmp(option_name, _T("check-filters"))) {
        _ftprintf(stdout, _T("%s\n"), getAVFilters().c_str());
        return 1;
    }
    if (0 == _tcscmp(option_name, _T("check-formats"))) {
        _ftprintf(stdout, _T("%s\n"), getAVFormats((RGYAVFormatType)(RGY_AVFORMAT_DEMUX | RGY_AVFORMAT_MUX)).c_str());
        return 1;
    }
#endif //ENABLE_AVSW_READER
    return 0;
}

//Ctrl + C ハンドラ
static bool g_signal_abort = false;
#pragma warning(push)
#pragma warning(disable:4100)
static void sigcatch(int sig) {
    g_signal_abort = true;
}
#pragma warning(pop)
static int set_signal_handler() {
    int ret = 0;
    if (SIG_ERR == signal(SIGINT, sigcatch)) {
        _ftprintf(stderr, _T("failed to set signal handler.\n"));
    }
    return ret;
}

#if defined(_WIN32) || defined(_WIN64)
static tstring getErrorFmtStr(uint32_t err) {
    TCHAR errmes[4097];
    FormatMessage(FORMAT_MESSAGE_FROM_SYSTEM, NULL, err, NULL, errmes, _countof(errmes), NULL);
    return errmes;
}

static int run_on_os_codepage() {
    auto exepath = getExePath();
    auto tmpexe = std::filesystem::path(PathRemoveExtensionS(exepath));
    tmpexe += strsprintf(_T("A_%x"), GetCurrentProcessId());
    tmpexe += std::filesystem::path(exepath).extension();
    std::filesystem::copy_file(exepath, tmpexe, std::filesystem::copy_options::overwrite_existing);

    SetLastError(0);
    HANDLE handle = BeginUpdateResourceW(tmpexe.wstring().c_str(), FALSE);
    if (handle == NULL) {
        auto lasterr = GetLastError();
        _ftprintf(stderr, _T("Failed to create temporary exe file: [%d] %s.\n"), lasterr, getErrorFmtStr(lasterr).c_str());
        return 1;
    }
    void *manifest = nullptr;
    int size = getEmbeddedResource(&manifest,_T("APP_OSCODEPAGE_MANIFEST"), _T("EXE_DATA"), NULL);
    if (size == 0) {
        _ftprintf(stderr, _T("Failed to load manifest for OS codepage mode.\n"));
        return 1;
    }
    SetLastError(0);
    if (!UpdateResourceW(handle, RT_MANIFEST, CREATEPROCESS_MANIFEST_RESOURCE_ID, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), manifest, size)) {
        auto lasterr = GetLastError();
        _ftprintf(stderr, _T("Failed to update manifest for ansi mode: [%d] %s.\n"), lasterr, getErrorFmtStr(lasterr).c_str());
        return 1;
    }
    SetLastError(0);
    if (!EndUpdateResourceW(handle, FALSE)) {
        auto lasterr = GetLastError();
        _ftprintf(stderr, _T("Failed to finish update manifest for OS codepage mode: [%d] %s.\n"), lasterr, getErrorFmtStr(lasterr).c_str());
        return 1;
    }

    const auto commandline = str_replace(str_replace(GetCommandLineW(),
        std::filesystem::path(exepath).filename(), std::filesystem::path(tmpexe).filename()),
        CODEPAGE_CMDARG, CODEPAGE_CMDARG_APPLIED);

    int ret = 0;
    try {
        DWORD flags = 0; // CREATE_NO_WINDOW;

        HANDLE hStdIn, hStdOut, hStdErr;
        DuplicateHandle(GetCurrentProcess(), GetStdHandle(STD_INPUT_HANDLE),  GetCurrentProcess(), &hStdIn,  0, TRUE, DUPLICATE_SAME_ACCESS);
        DuplicateHandle(GetCurrentProcess(), GetStdHandle(STD_OUTPUT_HANDLE), GetCurrentProcess(), &hStdOut, 0, TRUE, DUPLICATE_SAME_ACCESS);
        DuplicateHandle(GetCurrentProcess(), GetStdHandle(STD_ERROR_HANDLE),  GetCurrentProcess(), &hStdErr, 0, TRUE, DUPLICATE_SAME_ACCESS);

        SECURITY_ATTRIBUTES sa;
        memset(&sa, 0, sizeof(SECURITY_ATTRIBUTES));
        sa.nLength = sizeof(sa);
        sa.lpSecurityDescriptor = NULL;
        sa.bInheritHandle = TRUE; //TRUEでハンドルを引き継ぐ

        STARTUPINFO si;
        memset(&si, 0, sizeof(STARTUPINFO));
        si.cb = sizeof(STARTUPINFO);
        //si.dwFlags |= STARTF_USESHOWWINDOW;
        si.dwFlags |= STARTF_USESTDHANDLES;
        //si.wShowWindow |= SW_SHOWMINNOACTIVE;
        si.hStdInput = hStdIn;
        si.hStdOutput = hStdOut;
        si.hStdError = hStdErr;

        PROCESS_INFORMATION pi;
        memset(&pi, 0, sizeof(PROCESS_INFORMATION));

        SetLastError(0);
        if (CreateProcess(nullptr, (LPWSTR)commandline.c_str(), &sa, nullptr, TRUE, flags, nullptr, nullptr, &si, &pi) == 0) {
            auto lasterr = GetLastError();
            _ftprintf(stderr, _T("Failed to run process in OS codepage mode: [%d] %s.\n"), lasterr, getErrorFmtStr(lasterr).c_str());
            ret = 1;
        } else {
            WaitForSingleObject(pi.hProcess, INFINITE);
            DWORD proc_ret = 0;
            if (GetExitCodeProcess(pi.hProcess, &proc_ret)) {
                ret = (int)proc_ret;
            }
            CloseHandle(pi.hProcess);
            CloseHandle(pi.hThread);
        }
    } catch (...) {
        ret = 1;
    }
    std::filesystem::remove(tmpexe);
    return ret;
}
#endif //#if defined(_WIN32) || defined(_WIN64)

RGY_ERR run_encode(sInputParams *params) {
    RGY_ERR sts = RGY_ERR_NONE; // return value check

    unique_ptr<CQSVPipeline> pPipeline(new CQSVPipeline);
    if (!pPipeline) {
        return RGY_ERR_MEMORY_ALLOC;
    }

    sts = pPipeline->Init(params);
    if (sts < RGY_ERR_NONE) return sts;

    pPipeline->SetAbortFlagPointer(&g_signal_abort);
    set_signal_handler();

    if (RGY_ERR_NONE != (sts = pPipeline->CheckCurrentVideoParam())) {
        return sts;
    }

    if (RGY_ERR_NONE != (sts = pPipeline->Run())) {
        return sts;
    }

    pPipeline->Close();

    return sts;
}

RGY_ERR run_benchmark(sInputParams *params) {
    using namespace std;
    RGY_ERR sts = RGY_ERR_NONE;
    tstring benchmarkLogFile = params->common.outputFilename;

    //テストする解像度
    const vector<pair<int, int>> test_resolution = { { 1920, 1080 }, { 1280, 720 } };

    //初回出力
    {
        params->input.dstWidth = test_resolution[0].first;
        params->input.dstHeight = test_resolution[0].second;
        params->nTargetUsage = MFX_TARGETUSAGE_BEST_SPEED;

        unique_ptr<CQSVPipeline> pPipeline(new CQSVPipeline);
        if (!pPipeline) {
            return RGY_ERR_MEMORY_ALLOC;
        }

        sts = pPipeline->Init(params);
        if (sts < RGY_ERR_NONE) return sts;

        pPipeline->SetAbortFlagPointer(&g_signal_abort);
        set_signal_handler();
        time_t current_time = time(NULL);
        struct tm *local_time = localtime(&current_time);

        TCHAR encode_info[4096] = { 0 };
        if (RGY_ERR_NONE != (sts = pPipeline->CheckCurrentVideoParam(encode_info, _countof(encode_info)))) {
            return sts;
        }

        bool hardware;
        mfxVersion ver;
        pPipeline->GetEncodeLibInfo(&ver, &hardware);

        auto enviroment_info = getEnviromentInfo();

        MemType memtype = pPipeline->GetMemType();

        basic_stringstream<TCHAR> ss;
        FILE *fp_bench = NULL;
        if (_tfopen_s(&fp_bench, benchmarkLogFile.c_str(), _T("a")) || NULL == fp_bench) {
            pPipeline->PrintMes(RGY_LOG_ERROR, _T("\nERROR: failed opening benchmark result file.\n"));
            return RGY_ERR_INVALID_HANDLE;
        } else {
            fprintf(fp_bench, "Started benchmark on %d.%02d.%02d %2d:%02d:%02d\n",
                1900 + local_time->tm_year, local_time->tm_mon + 1, local_time->tm_mday, local_time->tm_hour, local_time->tm_min, local_time->tm_sec);
            fprintf(fp_bench, "Input File: %s\n", tchar_to_string(params->common.inputFilename).c_str());
            fprintf(fp_bench, "Basic parameters of the benchmark\n"
                              " (Target Usage and output resolution will be changed)\n");
            fprintf(fp_bench, "%s\n\n", tchar_to_string(encode_info).c_str());
            fprintf(fp_bench, "%s", tchar_to_string(enviroment_info).c_str());
            fprintf(fp_bench, "QSV: QSVEncC %s (%s) / API[%s]: v%d.%02d / %s\n",
                VER_STR_FILEVERSION, tchar_to_string(BUILD_ARCH_STR).c_str(), (hardware) ? "hw" : "sw", ver.Major, ver.Minor, tchar_to_string(MemTypeToStr(memtype)).c_str());
            fprintf(fp_bench, "\n");
            fclose(fp_bench);
        }
        basic_ofstream<TCHAR> benchmark_log_test_open(benchmarkLogFile, ios::out | ios::app);
        if (!benchmark_log_test_open.good()) {
            pPipeline->PrintMes(RGY_LOG_ERROR, _T("\nERROR: failed opening benchmark result file.\n"));
            return RGY_ERR_INVALID_HANDLE;
        }
        benchmark_log_test_open << ss.str();
        benchmark_log_test_open.close();

        sts = pPipeline->Run();

        EncodeStatusData data = { 0 };
        sts = pPipeline->GetEncodeStatusData(&data);

        pPipeline->Close();
    }

    //ベンチマークの集計データ
    typedef struct benchmark_t {
        pair<int, int> resolution;
        int targetUsage;
        double fps;
        double bitrate;
        double cpuUsagePercent;
    } benchmark_t;

    //対象
    vector<CX_DESC> list_target_quality;
    for (uint32_t i = 0; i < _countof(list_quality); i++) {
        if (list_quality[i].desc) {
            int test = 1 << list_quality[i].value;
            if (params->nBenchQuality & test) {
                list_target_quality.push_back(list_quality[i]);
            }
        }
    }

    //解像度ごとに、target usageを変化させて測定
    vector<vector<benchmark_t>> benchmark_result;
    benchmark_result.reserve(test_resolution.size() * list_target_quality.size());

    for (uint32_t i = 0; RGY_ERR_NONE == sts && !g_signal_abort && i < list_target_quality.size(); i++) {
        params->nTargetUsage = list_target_quality[i].value;
        vector<benchmark_t> benchmark_per_target_usage;
        for (const auto& resolution : test_resolution) {
            params->input.dstWidth = resolution.first;
            params->input.dstHeight = resolution.second;

            unique_ptr<CQSVPipeline> pPipeline(new CQSVPipeline);
            if (!pPipeline) {
                return RGY_ERR_MEMORY_ALLOC;
            }

            if (RGY_ERR_NONE != (sts = pPipeline->Init(params))) {
                break;
            }

            pPipeline->SetAbortFlagPointer(&g_signal_abort);
            set_signal_handler();
            if (RGY_ERR_NONE != (sts = pPipeline->CheckCurrentVideoParam())) {
                return sts;
            }
            if (RGY_ERR_NONE != (sts = pPipeline->Run())) {
                return sts;
            }

            EncodeStatusData data = { 0 };
            sts = pPipeline->GetEncodeStatusData(&data);

            pPipeline->Close();

            benchmark_t result;
            result.resolution      = resolution;
            result.targetUsage     = list_target_quality[i].value;
            result.fps             = data.encodeFps;
            result.bitrate         = data.bitrateKbps;
            result.cpuUsagePercent = data.CPUUsagePercent;
            benchmark_per_target_usage.push_back(result);

            _ftprintf(stderr, _T("\n"));

            if (RGY_ERR_NONE != sts || g_signal_abort)
                break;
        }

        benchmark_result.push_back(benchmark_per_target_usage);
    }

    //結果を出力
    if (RGY_ERR_NONE == sts && benchmark_result.size()) {
        basic_stringstream<TCHAR> ss;

        uint32_t maxLengthOfTargetUsageDesc = 0;
        for (uint32_t i = 0; i < list_target_quality.size(); i++) {
            maxLengthOfTargetUsageDesc = max(maxLengthOfTargetUsageDesc, (uint32_t)_tcslen(list_target_quality[i].desc));
        }

        FILE *fp_bench = NULL;
        if (_tfopen_s(&fp_bench, benchmarkLogFile.c_str(), _T("a")) || NULL == fp_bench) {
            _ftprintf(stderr, _T("\nERROR: failed opening benchmark result file.\n"));
            return RGY_ERR_INVALID_HANDLE;
        } else {
            fprintf(fp_bench, "TargetUsage ([TU-1]:Best Quality) ～ ([TU-7]:Fastest Speed)\n\n");

            fprintf(fp_bench, "Encode Speed (fps)\n");
            fprintf(fp_bench, "TargetUsage");
            for (const auto& resolution : test_resolution) {
                fprintf(fp_bench, ",   %dx%d", resolution.first, resolution.second);
            }
            fprintf(fp_bench, "\n");

            for (const auto &benchmark_per_target_usage : benchmark_result) {
                fprintf(fp_bench, " 　　TU-%d", benchmark_per_target_usage[0].targetUsage);
                for (const auto &result : benchmark_per_target_usage) {
                    fprintf(fp_bench, ",　　　%6.2f", result.fps);
                }
                fprintf(fp_bench, "\n");
            }
            fprintf(fp_bench, "\n");

            fprintf(fp_bench, "Bitrate (kbps)\n");
            fprintf(fp_bench, "TargetUsage");
            for (const auto& resolution : test_resolution) {
                fprintf(fp_bench, ",   %dx%d", resolution.first, resolution.second);
            }
            fprintf(fp_bench, "\n");
            for (const auto &benchmark_per_target_usage : benchmark_result) {
                fprintf(fp_bench, " 　　TU-%d", benchmark_per_target_usage[0].targetUsage);
                for (const auto &result : benchmark_per_target_usage) {
                    fprintf(fp_bench, ",　　　%6d", (int)(result.bitrate + 0.5));
                }
                fprintf(fp_bench, "\n");
            }
            fprintf(fp_bench, "\n");

            fprintf(fp_bench, "CPU Usage (%%)\n");
            fprintf(fp_bench, "TargetUsage");
            for (const auto& resolution : test_resolution) {
                fprintf(fp_bench, ",   %dx%d", resolution.first, resolution.second);
            }
            fprintf(fp_bench, "\n");
            for (const auto &benchmark_per_target_usage : benchmark_result) {
                fprintf(fp_bench, " 　　TU-%d", benchmark_per_target_usage[0].targetUsage);
                for (const auto &result : benchmark_per_target_usage) {
                    fprintf(fp_bench, ",　　　%6.2f", result.cpuUsagePercent);
                }
                fprintf(fp_bench, "\n");
            }
            fprintf(fp_bench, "\n");
            fclose(fp_bench);
            _ftprintf(stderr, _T("\nFinished benchmark.\n"));
        }
    } else {
        rgy_print_stderr(RGY_LOG_ERROR, _T("\nError occurred during benchmark.\n"));
    }

    return sts;
}

// Paramsとabortはserverの次要求やcallbackのstackから独立して保持する。
struct PreviewCleanupContext {
    sInputParams params;
    std::atomic<bool> abort{false};
    std::unique_ptr<CQSVPipeline> pipeline;
    bool allowDeferred = false;
};

// process/sessionとloaderの設定だけを比較し、フィルタ編集や移動はbarrierにしない。
static std::vector<tstring> preview_cleanup_signature(const sInputParams& p) {
    std::vector<tstring> signature;
    std::basic_ostringstream<TCHAR> value;
    value << (int)p.backend << _T(':') << (int)p.memType << _T(':') << (int)p.device
        << _T(':') << p.nSessionThreads << _T(':') << p.nSessionThreadPriority << _T(':') << p.gpuCopy
        << _T(':') << p.ctrl.enableOpenCL << _T(':') << (int)p.ctrl.enableVulkan;
    signature.push_back(value.str());
    const auto process = p.ctrl.threadParams.get(RGYThreadType::PROCESS);
    signature.push_back(process.to_string(RGYParamThreadType::affinity));
    signature.push_back(process.to_string(RGYParamThreadType::priority));
    signature.push_back(process.to_string(RGYParamThreadType::throttling));
    return signature;
}

static bool preview_cleanup_supported(const sInputParams& p) {
#if defined(_WIN32) || defined(_WIN64)
    // 未監査の外部runtimeとprocess共有profilingは同期経路に限定する。
    return p.codec == RGY_CODEC_RAW && !p.ctrl.parallelEnc.isEnabled()
        && !p.bBenchmark && !p.ctrl.perfMonitorSelect && !p.ctrl.perfMonitorSelectMatplot && !p.vpp.checkPerformance && p.ctrl.clPerfDumpDir.empty() && p.ctrl.clPerfTimelineSec == 0.0
        && !p.vpp.onnx.enable && !p.vpp.onnxDeint.enable && !p.vpp.rife_ov.enable
        && !p.vpp.libplacebo_tonemapping.enable && !p.vpp.libplacebo_deband.enable && p.vpp.libplacebo_shader.empty()
        && !isLibplaceboResizeFiter(p.vpp.resize_algo);
#else
    (void)p;
    return false;
#endif
}

static RGY_ERR run_encode_params(sInputParams& Params, std::atomic<bool> *previewAbort = nullptr,
    const std::shared_ptr<PreviewCleanupContext>& context = {}) {
    unique_ptr<CQSVPipeline> pPipeline(new CQSVPipeline);
    if (!pPipeline) {
        return RGY_ERR_MEMORY_ALLOC;
    }

    auto sts = pPipeline->Init(&Params);
    if (sts < RGY_ERR_NONE) return sts;

    if (previewAbort) {
        pPipeline->SetPreviewAbortFlagPointer(previewAbort);
    } else {
        pPipeline->SetAbortFlagPointer(&g_signal_abort);
        set_signal_handler();
    }

    if ((sts = pPipeline->CheckCurrentVideoParam()) != RGY_ERR_NONE) {
        return sts;
    }

    sts = pPipeline->Run();
    if ((sts == RGY_ERR_NONE || sts == RGY_ERR_ABORTED)
        && context && context->allowDeferred && pPipeline->PreparePreviewCleanup()) {
        context->abort.store(previewAbort->load());
        pPipeline->SetPreviewAbortFlagPointer(&context->abort);
        if (pPipeline->m_pQSVLog) pPipeline->m_pQSVLog->setLogLevelAll(RGYParamLogLevel(RGY_LOG_QUIET));
        context->pipeline = std::move(pPipeline);
        return sts;
    }
    if (sts != RGY_ERR_NONE) return sts;

    pPipeline->Close();
    if (!Params.ctrl.parallelEnc.isChild()) {
        cl_perf_generate_report(Params.ctrl.clPerfDumpDir, Params.ctrl.clPerfDisasmTool, Params.ctrl.clPerfOclocPath, Params.ctrl.clPerfRgaPath, Params.ctrl.pythonPath);
    }
    pPipeline->PrintMes(RGY_LOG_INFO, _T("\nProcessing finished\n"));
    return sts;
}

int run(int argc, TCHAR *argv[]) {
#if defined(_WIN32) || defined(_WIN64)
    _tsetlocale(LC_CTYPE, _T(".UTF8"));
#endif //#if defined(_WIN32) || defined(_WIN64)

    bool previewServer = false;
    for (int iarg = 1; iarg < argc; iarg++) {
        if (_tcscmp(argv[iarg], _T("--preview-server")) == 0) previewServer = true;
    }
    if (previewServer) {
        std::vector<tstring> defaults;
        for (int iarg = 1; iarg < argc; iarg++) {
            if (_tcscmp(argv[iarg], _T("--preview-server")) == 0) continue;
            if (_tcscmp(argv[iarg], _T("--log-level")) != 0 || iarg + 1 >= argc) {
                _ftprintf(stderr, _T("--preview-server: Invalid startup arguments.\n"));
                return 1;
            }
            defaults.push_back(argv[iarg]);
            defaults.push_back(argv[++iarg]);
        }
        rgy_output_set_preview_server_mode(true);
#if defined(_WIN32) || defined(_WIN64)
        // 要求の重複中も取得/解放の対を変えない、server固有のtimer lease。
        struct PreviewTimerLease {
            bool acquired = (timeBeginPeriod(1) == TIMERR_NOERROR);
            ~PreviewTimerLease() { if (acquired) timeEndPeriod(1); }
        } timerLease;
#endif
        // 要求間でもVPLランタイムの参照を保持する。
        const auto loader = MFXLoad();
        std::future<void> previousCleanup;
        std::vector<tstring> previousSignature;
        auto callback = [defaults, &previousCleanup, &previousSignature](const std::vector<tstring>& args, std::atomic<bool> *abort, bool windowSeek, int64_t outputStartUs) -> RGY_ERR {
            auto mergedArgs = defaults;
            mergedArgs.insert(mergedArgs.end(), args.begin(), args.end());
            auto previewArgv = rgy_cmd_selftest_argv(mergedArgs);
            auto context = std::make_shared<PreviewCleanupContext>();
            if (parse_cmd(&context->params, previewArgv.data(), (int)previewArgv.size() - 1) != 0) {
                return RGY_ERR_INVALID_PARAM;
            }
            // 出力開始時刻(outputStartUs)は入力の絶対時刻なので、出力の時刻が入力の絶対時刻になる場合だけ受け付ける。
            // 窓の読み込みと--timestamp-passthroughが必要で、--trimや割合指定の--seekとは組み合わせない。
            // --seekなし(先頭から読む)の要求は、先頭のフレームから表示に使うので、出力開始時刻を指定する対象にしない。
            if (outputStartUs != INT64_MIN && (!windowSeek || !context->params.common.timestampPassThrough
                || context->params.common.seekSec <= 0 || context->params.common.seekRatio > 0
                || context->params.common.nTrimCount > 0)) return RGY_ERR_INVALID_PARAM;
            context->allowDeferred = preview_cleanup_supported(context->params);
            const auto signature = preview_cleanup_signature(context->params);
            const bool allowOverlap = context->allowDeferred && signature == previousSignature;
            const bool logCleanup = context->params.ctrl.loglevel.get(RGY_LOGT_CORE) <= RGY_LOG_DEBUG;
            const bool barrier = !allowOverlap && previousCleanup.valid();
            // DEBUG時だけ、次Initの入口で旧解放が実行中だったかを確認する。
            const bool overlap = logCleanup && allowOverlap && previousCleanup.valid()
                && previousCleanup.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
            if (barrier) previousCleanup.get();
            RGYPreviewInputScope windowScope(windowSeek, abort, outputStartUs);
            const auto result = run_encode_params(context->params, abort, context);
            bool deferred = false;
            bool fallback = false;
            if (context->pipeline) {
                // 旧解放を回収してから次の解放を開始し、パイプラインを最大2つに保つ。
                if (previousCleanup.valid()) previousCleanup.get();
                previousSignature = signature;
                try {
                    previousCleanup = std::async(std::launch::async, [context]() { context->pipeline.reset(); });
                    deferred = true;
                } catch (...) {
                    // スレッドを作れない場合も、params/abortより先に同期解放する。
                    context->pipeline.reset();
                    previousSignature.clear();
                    fallback = true;
                }
            }
            if (logCleanup) fprintf(stderr, "Preview cleanup: overlap=%d deferred=%d barrier=%d fallback=%d\n",
                overlap, deferred, barrier, fallback);
            // 入力の非同期初期化で中断が上位の入力エラーへ丸められても、runの取消として返す。
            return windowSeek && abort && abort->load() && result != RGY_ERR_NONE ? RGY_ERR_ABORTED : result;
        };
        auto probe = [defaults](const std::vector<tstring>& args, bool& history) -> RGY_ERR {
            history = true;
            auto mergedArgs = defaults;
            mergedArgs.insert(mergedArgs.end(), args.begin(), args.end());
            auto previewArgv = rgy_cmd_selftest_argv(mergedArgs);
            sInputParams params;
            if (parse_cmd(&params, previewArgv.data(), (int)previewArgv.size() - 1) != 0) return RGY_ERR_INVALID_PARAM;
            if (rgy_preview_external_history(params)) return RGY_ERR_NONE;
            const auto filters = CQSVPipeline::CreateVppFilterOrder(&params, false, cropEnabled(params.input.crop), rgy_preview_resize_type(params.input, params.vpp));
            for (const auto type : filters) {
                // MFXとOpenCLの色変換はどちらも1枚で完結し、入力VUIによる分岐に依存しない。
                if (type == VppType::MFX_COLORSPACE) continue;
                if (rgy_preview_filter_depends_on_history(type, params.vpp)) return RGY_ERR_NONE;
            }
            history = false;
            return RGY_ERR_NONE;
        };
        const int result = rgy_preview_server_main(callback, "QSVEnc", VER_STR_FILEVERSION, probe, true, true);
        // contextのabort/paramsを含めて回収し、VPLを先にアンロードしない。
        if (previousCleanup.valid()) previousCleanup.get();
        if (loader) MFXUnload(loader);
        return result;
    }

    if (argc == 1) {
        show_version();
        show_help();
        return 1;
    }

#if defined(_WIN32) || defined(_WIN64)
    if (GetACP() == CODE_PAGE_UTF8) {
        bool switch_to_os_cp = false;
        for (int iarg = 1; iarg < argc; iarg++) {
            if (iarg + 1 < argc
                && _tcscmp(argv[iarg + 0], CODEPAGE_CMDARG) == 0) {
                if (_tcscmp(argv[iarg + 1], _T("os")) == 0) {
                    switch_to_os_cp = true;
                } else if (_tcscmp(argv[iarg + 1], _T("utf8")) == 0) {
                    switch_to_os_cp = false;
                } else {
                    _ftprintf(stderr, _T("Unknown option for %s.\n"), CODEPAGE_CMDARG);
                    return 1;
                }
            }
        }
        if (switch_to_os_cp) {
            return run_on_os_codepage();
        }
    }
#endif //#if defined(_WIN32) || defined(_WIN64)

    //log-levelの取得
    RGYParamLogLevel loglevelPrint(RGY_LOG_ERROR);
    for (int iarg = 1; iarg < argc - 1; iarg++) {
        if (tstring(argv[iarg]) == _T("--log-level")) {
            parse_log_level_param(argv[iarg], argv[iarg + 1], loglevelPrint);
            break;
        }
    }

    // 照会オプションより後に指定された backend も反映する。
    QSVBackend backendPrint = QSVBackend::Auto;
    for (int iarg = 1; iarg < argc; iarg++) {
        if (_tcscmp(argv[iarg], _T("--backend")) != 0) continue;
#if ENABLE_VAAPI || ENABLE_PROBE_BUILD
        const auto value = iarg + 1 < argc ? get_value_from_chr(list_qsv_backend, argv[iarg + 1]) : PARSE_ERROR_FLAG;
        if (value == PARSE_ERROR_FLAG) {
            print_cmd_error_invalid_value(_T("backend"), iarg + 1 < argc ? argv[iarg + 1] : _T(""), list_qsv_backend);
            return 1;
        }
        backendPrint = (QSVBackend)value;
        iarg++;
#else
        _ftprintf(stderr, _T("Unknown option: --backend\n"));
        return 1;
#endif
    }

    RGY_PROBE(rgy_probe::set_backends(qsv_probe_backend_name(backendPrint), nullptr));
    // device IDの取得
    QSVDeviceNum deviceNum = QSVDeviceNum::AUTO;
    for (int iarg = 1; iarg < argc; iarg++) {
        const TCHAR *option_name = nullptr;
        if (argv[iarg][0] == _T('-')) {
            if (argv[iarg][1] == _T('\0')) {
                continue;
            } else if (argv[iarg][1] == _T('-')) {
                option_name = &argv[iarg][2];
            } else if (argv[iarg][2] == _T('\0')) {
                if (nullptr == (option_name = cmd_short_opt_to_long(argv[iarg][1]))) {
                    continue;
                }
            }
        }
        if (option_name != nullptr) {
            const auto *arg = (iarg + 1 < argc) ? argv[iarg + 1] : _T("");
            int ret = ParseDeviceOption(option_name, arg, deviceNum);
            if (ret != 0) {
#if ENABLE_PROBE_BUILD
                if (rgy_probe::active() && _tcscmp(option_name, _T("device")) == 0) {
                    TCHAR *end = nullptr;
                    const auto device = _tcstol(arg, &end, 10);
                    if (end != arg && *end == _T('\0') && device > (int)QSVDeviceNum::MAX) {
                        continue;
                    }
                    return 1;
                }
#endif
                return ret == 1 ? 0 : 1;
            }
        }
    }

    for (int iarg = 1; iarg < argc; iarg++) {
        const TCHAR *option_name = nullptr;
        if (argv[iarg][0] == _T('-')) {
            if (argv[iarg][1] == _T('\0')) {
                continue;
            } else if (argv[iarg][1] == _T('-')) {
                option_name = &argv[iarg][2];
            } else if (argv[iarg][2] == _T('\0')) {
                if (nullptr == (option_name = cmd_short_opt_to_long(argv[iarg][1]))) {
                    continue;
                }
            }
        }
        if (option_name != nullptr) {
            int ret = parse_print_options(option_name, (iarg+1 < argc) ? argv[iarg+1] : _T(""), deviceNum, loglevelPrint, backendPrint);
            if (ret != 0) {
                return ret == 1 ? 0 : 1;
            }
        }
    }

    //optionファイルの読み取り
    std::vector<tstring> argvCnfFile;
    for (int iarg = 1; iarg < argc; iarg++) {
        const TCHAR *option_name = nullptr;
        if (argv[iarg][0] == _T('-')) {
            if (argv[iarg][1] == _T('\0')) {
                continue;
            } else if (argv[iarg][1] == _T('-')) {
                option_name = &argv[iarg][2];
            }
        }
        if (option_name != nullptr
            && tstring(option_name) == _T("option-file")) {
            if (iarg + 1 >= argc) {
                _ftprintf(stderr, _T("option file name is not specified.\n"));
                return -1;
            }
            tstring cnffile = argv[iarg + 1];
            vector_cat(argvCnfFile, cmd_from_config_file(argv[iarg + 1]));
        }
    }

    vector<const TCHAR *> argvCopy(argv, argv + argc);
    //optionファイルのパラメータを追加
    for (size_t i = 0; i < argvCnfFile.size(); i++) {
        if (argvCnfFile[i].length() > 0) {
            argvCopy.push_back(argvCnfFile[i].c_str());
        }
    }
    argvCopy.push_back(_T(""));

    sInputParams Params;
    int ret = parse_cmd(&Params, argvCopy.data(), (int)argvCopy.size()-1);
    if (ret >= 1) {
        return 1;
    }
#if ENABLE_PROBE_BUILD
    switch (Params.codec) {
    case RGY_CODEC_H264: rgy_probe::set_codec("h264"); break;
    case RGY_CODEC_HEVC: rgy_probe::set_codec("hevc"); break;
    case RGY_CODEC_AV1:  rgy_probe::set_codec("av1"); break;
    default: break;
    }
    rgy_probe::set_backends(qsv_probe_backend_name(Params.backend), nullptr);
    if (rgy_probe::active() && (int)Params.device > (int)QSVDeviceNum::MAX) {
        rgy_probe::event("enumerate");
        rgy_probe::remember_failure(rgy_probe::failure("device_not_visible", nullptr, nullptr, "The requested device number is outside the supported range."));
        return RGY_ERR_DEVICE_NOT_FOUND;
    }
#endif

#if defined(_WIN32) || defined(_WIN64)
    //set stdin to binary mode when using pipe input
    if (Params.common.inputFilename == _T("-")) {
        if (_setmode( _fileno( stdin ), _O_BINARY ) == -1) {
            _ftprintf(stderr, _T("Error: failed to switch stdin to binary mode."));
            return 1;
        }
    }

    //set stdout to binary mode when using pipe output
    if (Params.common.outputFilename == _T("-")) {
        if (_setmode( _fileno( stdout ), _O_BINARY ) == -1) {
            _ftprintf(stderr, _T("Error: failed to switch stdout to binary mode."));
            return 1;
        }
    }

    if (check_locale_is_ja()) {
        _tsetlocale(LC_ALL, _T("Japanese"));
    }
#endif //#if defined(_WIN32) || defined(_WIN64)
    if (Params.ctrl.processMonitorDevUsageReset) {
        return processMonitorRGYDeviceResetEntry();
    }
    if (Params.ctrl.processMonitorDevUsage) {
        return processMonitorRGYDeviceUsage((int)Params.device);
    }
    if (Params.bBenchmark) {
        return run_benchmark(&Params);
    }
    const auto result = run_encode_params(Params);
    RGY_PROBE(rgy_probe::finish_report(result));
    return result;
}

#if defined(__linux__) && ENABLE_VAAPI
// 別プロセスで検査し、VPL の初期化失敗が呼び出し元の VA-API に影響しないようにする。
static int check_qsv_backend(int argc, TCHAR *argv[]) {
    if (argc != 3 || argv[2][0] == _T('\0')) {
        return 2;
    }
    int deviceId = 0;
    for (const TCHAR *ptr = argv[2]; *ptr != _T('\0'); ptr++) {
        if (*ptr < _T('0') || *ptr > _T('9')) {
            return 2;
        }
        deviceId = deviceId * 10 + (*ptr - _T('0'));
        if (deviceId > (int)QSVDeviceNum::MAX) {
            return 2;
        }
    }

    // 親と同じ列挙処理を使い、OpenCL・Vulkan・機能キャッシュは使用しない。
    auto log = std::make_shared<RGYLog>(nullptr, RGY_LOG_QUIET);
    const auto devices = getDeviceList((QSVDeviceNum)deviceId, false, RGYParamInitVulkan::Disable,
        VA_MEMORY, MFXVideoSession2Params(), nullptr, log);
    return devices.empty() ? 1 : 0;
}
#endif

#include "rgy_delay_load_hook.h"

#if ENABLE_PROBE_BUILD
static void qsv_probe_encode_caps(rgy_probe::Json& item, const QSVDevice& device, const std::shared_ptr<RGYLog>& log) {
    constexpr std::array codecs = { RGY_CODEC_H264, RGY_CODEC_HEVC, RGY_CODEC_AV1 };
#if ENABLE_VAAPI
    if (device.va()) {
        rgy_probe::set_encode_caps(item, device.va()->encCaps(codecs[0]).available,
            device.va()->encCaps(codecs[1]).available, device.va()->encCaps(codecs[2]).available);
        return;
    }
#endif
    // --check-hwと同じCQPの照会を、列挙したデバイスに対して行う。
    const auto features = MakeFeatureListPerCodec(device.deviceNum(), { MFX_RATECONTROL_CQP },
        std::vector<RGY_CODEC>(codecs.begin(), codecs.end()), log, true);
    std::array<bool, codecs.size()> available{};
    for (size_t index = 0; index < codecs.size(); ++index) {
        bool queried = false;
        for (const auto& feature : features) {
            if (feature.codec != codecs[index]) continue;
            const auto cqp = feature.feature.find(MFX_RATECONTROL_CQP);
            if (cqp == feature.feature.end()) continue;
            queried = true;
            available[index] |= (cqp->second & ENC_FEATURE_CURRENT_RC) != 0;
        }
        if (!queried) {
            rgy_probe::set_encode_failure(item, rgy_probe::failure("session_open_failed", "MakeFeatureListPerCodec",
                nullptr, "Could not query encode capabilities for this device."));
            return;
        }
    }
    rgy_probe::set_encode_caps(item, available[0], available[1], available[2]);
}

static int qsv_probe_devices(const char *backend) {
    auto log = std::make_shared<RGYLog>(nullptr, RGY_LOG_INFO);
    std::vector<std::unique_ptr<QSVDevice>> devices;
#if ENABLE_VAAPI
    if (std::strcmp(backend, "vaapi") == 0) {
        devices = getDeviceListVA(QSVDeviceNum::AUTO, false, log);
    } else
#else
    (void)backend;
#endif
    {
        devices = getDeviceList(QSVDeviceNum::AUTO, false, RGYParamInitVulkan::Disable,
            sInputParams().memType, MFXVideoSession2Params(), nullptr, log);
    }
    auto list = rgy_probe::Json::array();
    for (const auto& device : devices) {
        auto item = device->probeIdentity();
        const auto hwName = device->hwdev() ? device->hwdev()->GetName() : tstring();
        item["name"] = rgy_probe::utf8((hwName.empty() ? device->name() : hwName).c_str());
        qsv_probe_encode_caps(item, *device, log);
        list.push_back(std::move(item));
    }
    if (list.empty()) {
        auto failure = rgy_probe::get_failure();
        if (failure.is_null()) failure = rgy_probe::failure("device_not_visible");
        rgy_probe::finish_list(std::move(list), std::move(failure));
        return 1;
    }
    rgy_probe::finish_list(std::move(list));
    return 0;
}
#endif

int _tmain(int argc, TCHAR *argv[]) {
#if defined(__linux__) && ENABLE_VAAPI
    // 自動選択が内部で起動する子プロセスは、診断専用バイナリの起動制限より先に処理する。
    if (argc >= 2 && _tcscmp(argv[1], _T("--check-qsv-backend")) == 0) {
        return check_qsv_backend(argc, argv);
    }
#endif
#if ENABLE_PROBE_BUILD
    return rgy_probe_main(argc, argv, "QSVEnc", VER_STR_FILEVERSION, ENCODER_REV, "qsv",
        {
            "qsv",
#if ENABLE_VAAPI
            "vaapi",
#endif
        }, nullptr, qsv_probe_devices, run, "auto");
#else
    int ret = 0;
    if (0 != (ret = run(argc, argv))) {
#if defined(_WIN32) || defined(_WIN64)
        rgy_print_stderr(RGY_LOG_ERROR, _T("QSVEncC.exe finished with error!\n"));
#else
        rgy_print_stderr(RGY_LOG_ERROR, _T("qsvencc finished with error!\n"));
#endif
    }
    return ret;
#endif
}
