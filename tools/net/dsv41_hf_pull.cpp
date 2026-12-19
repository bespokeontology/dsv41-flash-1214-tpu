// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 multi-threaded Hugging Face HTTP/2 byte-range downloader for
// kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4 (8,192 B DMA-aligned .safetensors).
//
// Design constraints (Wave-15 Track B, TPU v6e-1 target):
//   * Zero Python anywhere. No external -dev libraries: only standard Linux/POSIX
//     plus the `curl` binary, so the exact same source compiles on a Colab Ubuntu VM.
//   * Zero ~/.cache duplication: the tool never reads or writes HF_HOME or
//     HUGGINGFACE_HUB_CACHE. Every byte lands directly in --out-dir, so the full
//     157.65 GiB checkpoint fits inside a ~242-253 GB Colab SSD.
//   * Parallel HTTP/2 206 byte ranges streamed with pwrite() straight into the
//     target file (no temporary part files, no rename window).
//   * Safe resume: a file whose size already matches is accepted as-is, and with
//     --verify-sha256 the existing bytes are re-hashed before being trusted.
//   * Standalone SHA-256 (no OpenSSL), so --verify-sha256 works everywhere.
//
// Build:  make bin/ernie55_hf_pull
// Usage:  bin/ernie55_hf_pull --repo <repo> --revision main --out-dir <dir>
//             --workers 8 --range-mib 64 --verify-sha256 --json-out receipt.json

#include "dsv41_json.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace {

using dsv41::JsonParser;
using dsv41::JsonValue;

// ---------------------------------------------------------------------------
// Standalone SHA-256 (FIPS 180-4). No OpenSSL, no -dev package.
// ---------------------------------------------------------------------------
class Sha256 {
public:
    static constexpr size_t kDigestBytes = 32;

    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6A09E667u; h_[1] = 0xBB67AE85u; h_[2] = 0x3C6EF372u; h_[3] = 0xA54FF53Au;
        h_[4] = 0x510E527Fu; h_[5] = 0x9B05688Cu; h_[6] = 0x1F83D9ABu; h_[7] = 0x5BE0CD19u;
        buf_len_ = 0;
        total_ = 0;
    }

    void update(const void* data, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_ += uint64_t(len);
        if (buf_len_ != 0) {
            const size_t need = 64u - buf_len_;
            const size_t take = (len < need) ? len : need;
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64u) {
                block(buf_);
                buf_len_ = 0;
            }
        }
        while (len >= 64u) {
            block(p);
            p += 64u;
            len -= 64u;
        }
        if (len != 0) {
            std::memcpy(buf_, p, len);
            buf_len_ = len;
        }
    }

    void finish(uint8_t out[kDigestBytes]) {
        const uint64_t bit_len = total_ * 8u;
        const uint8_t pad = 0x80u;
        update(&pad, 1);
        const uint8_t zero = 0x00u;
        while (buf_len_ != 56u) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[size_t(i)] = uint8_t(bit_len >> (56 - 8 * i));
        update(len_be, 8);
        for (int i = 0; i < 8; ++i) {
            out[size_t(4 * i + 0)] = uint8_t(h_[size_t(i)] >> 24);
            out[size_t(4 * i + 1)] = uint8_t(h_[size_t(i)] >> 16);
            out[size_t(4 * i + 2)] = uint8_t(h_[size_t(i)] >> 8);
            out[size_t(4 * i + 3)] = uint8_t(h_[size_t(i)]);
        }
    }

    static std::string hex(const uint8_t digest[kDigestBytes]) {
        static const char* kHex = "0123456789abcdef";
        std::string out;
        out.reserve(2 * kDigestBytes);
        for (size_t i = 0; i < kDigestBytes; ++i) {
            out.push_back(kHex[size_t(digest[i] >> 4)]);
            out.push_back(kHex[size_t(digest[i] & 0x0Fu)]);
        }
        return out;
    }

    static std::string hex_file(const std::string& path, bool* ok) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            if (ok) *ok = false;
            return std::string();
        }
        Sha256 s;
        char buf[1u << 20];
        while (ifs) {
            ifs.read(buf, sizeof(buf));
            const std::streamsize n = ifs.gcount();
            if (n > 0) s.update(buf, size_t(n));
        }
        uint8_t d[kDigestBytes];
        s.finish(d);
        if (ok) *ok = true;
        return hex(d);
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void block(const uint8_t* p) {
        static const uint32_t kK[64] = {
            0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
            0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u, 0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
            0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu, 0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
            0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u, 0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
            0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
            0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
            0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
            0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u};

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[size_t(i)] = (uint32_t(p[size_t(4 * i)]) << 24) | (uint32_t(p[size_t(4 * i + 1)]) << 16) |
                           (uint32_t(p[size_t(4 * i + 2)]) << 8) | uint32_t(p[size_t(4 * i + 3)]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[size_t(i - 15)], 7) ^ rotr(w[size_t(i - 15)], 18) ^ (w[size_t(i - 15)] >> 3);
            const uint32_t s1 = rotr(w[size_t(i - 2)], 17) ^ rotr(w[size_t(i - 2)], 19) ^ (w[size_t(i - 2)] >> 10);
            w[size_t(i)] = w[size_t(i - 16)] + s0 + w[size_t(i - 7)] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + kK[size_t(i)] + w[size_t(i)];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    uint32_t h_[8];
    uint8_t  buf_[64];
    size_t   buf_len_ = 0;
    uint64_t total_ = 0;
};

// ---------------------------------------------------------------------------
// curl-based HTTP/2 transport (the `curl` binary only, no libcurl linkage)
// ---------------------------------------------------------------------------
std::string url_escape(const std::string& in) {
    static const char* kHex = "0123456789ABCDEF";
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        const bool safe = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                          c == '/' || c == '.' || c == '_' || c == '-' || c == '~';
        if (safe) {
            out.push_back(char(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[size_t(c >> 4)]);
            out.push_back(kHex[size_t(c & 0x0Fu)]);
        }
    }
    return out;
}

bool curl_stdout(const std::string& url, std::string* out, int max_retries = 4) {
    for (int attempt = 0; attempt < max_retries; ++attempt) {
        const std::string cmd = "curl -fsSL --http2 --retry 2 --retry-delay 2 --connect-timeout 20 "
                                "--max-time 300 '" + url + "'";
        FILE* fp = popen(cmd.c_str(), "r");
        if (fp == nullptr) return false;
        std::string acc;
        char buf[1u << 16];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) acc.append(buf, n);
        const int rc = pclose(fp);
        if (rc == 0) {
            if (out != nullptr) *out = std::move(acc);
            return true;
        }
        std::this_thread::sleep_for(std::chrono::seconds(2 + attempt * 2));
    }
    return false;
}

bool curl_range(const std::string& url, uint64_t start, uint64_t end_excl, uint8_t* dst,
                size_t expect, int max_retries = 6) {
    for (int attempt = 0; attempt < max_retries; ++attempt) {
        char cmd[4096];
        std::snprintf(cmd, sizeof(cmd),
                      "curl -fsSL --http2 --retry 2 --retry-delay 2 --connect-timeout 20 --max-time 900 "
                      "-r %llu-%llu '%s'",
                      static_cast<unsigned long long>(start),
                      static_cast<unsigned long long>(end_excl - 1ULL), url.c_str());
        FILE* fp = popen(cmd, "r");
        if (fp == nullptr) return false;
        size_t got = 0;
        while (got < expect) {
            const size_t n = std::fread(dst + got, 1, expect - got, fp);
            if (n == 0) break;
            got += n;
        }
        const int rc = pclose(fp);
        if (rc == 0 && got == expect) return true;
        std::this_thread::sleep_for(std::chrono::seconds(2 + attempt * 2));
    }
    return false;
}

// ---------------------------------------------------------------------------
// Model tree
// ---------------------------------------------------------------------------
struct RemoteFile {
    std::string path;
    uint64_t    size = 0;
    std::string oid;
};

struct Options {
    std::string repo     = "kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4";
    std::string revision = "main";
    std::string out_dir  = ".";
    int         workers  = 8;
    int         range_mib = 64;
    bool        verify_sha256 = false;
    bool        skip_existing = true;
    std::string json_out;
    std::vector<std::string> filters;
};

void usage(const char* argv0) {
    std::printf(
        "usage: %s [--repo R] [--revision V] [--out-dir D] [--workers N] [--range-mib N]\n"
        "          [--filter SUBSTR]... [--verify-sha256] [--skip-existing] [--json-out F]\n"
        "  --repo         Hugging Face repo id (default %s)\n"
        "  --revision     git revision (default main)\n"
        "  --out-dir      destination root; files land at <out-dir>/<repo path> (default .)\n"
        "  --workers      parallel HTTP/2 range workers (default 8)\n"
        "  --range-mib    byte-range size in MiB (default 64)\n"
        "  --filter       repeatable path substring filter (a file must match at least one)\n"
        "  --verify-sha256  verify against SHA256SUMS.txt when the file is listed\n"
        "  --skip-existing  trust an existing file whose size already matches (default on)\n"
        "  --json-out     write a machine-readable download receipt to this path\n",
        argv0, "kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4");
}

bool parse_args(int argc, char** argv, Options* o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", flag);
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (a == "--repo")            o->repo = next("--repo");
        else if (a == "--revision")   o->revision = next("--revision");
        else if (a == "--out-dir")    o->out_dir = next("--out-dir");
        else if (a == "--workers")    o->workers = std::atoi(next("--workers").c_str());
        else if (a == "--range-mib")  o->range_mib = std::atoi(next("--range-mib").c_str());
        else if (a == "--filter")     o->filters.push_back(next("--filter"));
        else if (a == "--verify-sha256")   o->verify_sha256 = true;
        else if (a == "--skip-existing")   o->skip_existing = true;
        else if (a == "--no-skip-existing") o->skip_existing = false;
        else if (a == "--json-out")   o->json_out = next("--json-out");
        else if (a == "--help" || a == "-h") { usage(argv[0]); std::exit(0); }
        else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            usage(argv[0]);
            return false;
        }
    }
    if (o->workers < 1) o->workers = 1;
    if (o->workers > 64) o->workers = 64;
    if (o->range_mib < 1) o->range_mib = 1;
    if (o->range_mib > 512) o->range_mib = 512;
    return true;
}

bool selected(const Options& o, const std::string& path) {
    if (o.filters.empty()) return true;
    for (const auto& f : o.filters) {
        if (path.find(f) != std::string::npos) return true;
    }
    return false;
}

std::string join_url(const Options& o, const std::string& relpath) {
    return "https://huggingface.co/" + o.repo + "/resolve/" + o.revision + "/" + url_escape(relpath);
}

bool fetch_tree(const Options& o, std::vector<RemoteFile>* files) {
    const std::string url = "https://huggingface.co/api/models/" + o.repo + "/tree/" + o.revision +
                            "?recursive=true";
    std::string body;
    if (!curl_stdout(url, &body)) {
        std::fprintf(stderr, "failed to enumerate %s\n", url.c_str());
        return false;
    }
    JsonValue root;
    try {
        root = JsonParser::parse(body);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tree JSON parse error: %s\n", e.what());
        return false;
    }
    if (!root.is_array()) {
        std::fprintf(stderr, "tree JSON is not an array\n");
        return false;
    }
    for (const auto& e : root.arr_val) {
        if (e.get("type").as_str() != "file") continue;
        RemoteFile f;
        f.path = e.get("path").as_str();
        f.size = uint64_t(e.get("size").as_int(0));
        f.oid  = e.get("oid").as_str();
        if (f.path.empty()) continue;
        files->push_back(std::move(f));
    }
    std::sort(files->begin(), files->end(),
              [](const RemoteFile& a, const RemoteFile& b) { return a.path < b.path; });
    return !files->empty();
}

bool load_sha_sums(const std::string& text, std::vector<std::pair<std::string, std::string>>* out) {
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.empty()) continue;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos || sp < 64) continue;
        std::string digest = line.substr(0, 64);
        std::string path = line.substr(sp);
        while (!path.empty() && (path.front() == ' ' || path.front() == '*')) path.erase(path.begin());
        if (digest.size() != 64) continue;
        out->emplace_back(digest, path);
    }
    return !out->empty();
}

struct Job {
    size_t   file_idx = 0;
    uint64_t start = 0;
    uint64_t end = 0;  // exclusive
};

struct FileResult {
    std::string path;
    uint64_t    size = 0;
    std::string sha256;
    std::string status = "pending";
};

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parse_args(argc, argv, &opt)) return 2;

    const auto t_start = std::chrono::steady_clock::now();
    std::printf("[HF-PULL] repo=%s revision=%s out=%s workers=%d range=%d MiB verify=%d\n",
                opt.repo.c_str(), opt.revision.c_str(), opt.out_dir.c_str(), opt.workers,
                opt.range_mib, int(opt.verify_sha256));

    std::vector<RemoteFile> all;
    if (!fetch_tree(opt, &all)) return 1;
    uint64_t repo_bytes = 0;
    for (const auto& f : all) repo_bytes += f.size;
    std::printf("[HF-PULL] tree: %zu files, %.2f GiB\n", all.size(),
                double(repo_bytes) / 1073741824.0);

    std::vector<RemoteFile> files;
    for (const auto& f : all) {
        if (selected(opt, f.path)) files.push_back(f);
    }
    uint64_t sel_bytes = 0;
    for (const auto& f : files) sel_bytes += f.size;
    std::printf("[HF-PULL] selected %zu files, %.2f GiB\n", files.size(),
                double(sel_bytes) / 1073741824.0);
    if (files.empty()) {
        std::fprintf(stderr, "no files matched the filters\n");
        return 1;
    }

    // SHA256SUMS.txt is fetched from the repo root when present (never from the cache).
    std::vector<std::pair<std::string, std::string>> sums;
    bool have_sums = false;
    {
        std::string body;
        if (curl_stdout(join_url(opt, "SHA256SUMS.txt"), &body, 2)) {
            have_sums = load_sha_sums(body, &sums);
        }
    }
    std::printf("[HF-PULL] SHA256SUMS: %s (%zu entries)\n", have_sums ? "present" : "absent",
                sums.size());

    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(opt.out_dir), ec);

    std::vector<FileResult> results;
    results.reserve(files.size());
    std::vector<int> todo;
    uint64_t skip_bytes = 0;
    for (size_t i = 0; i < files.size(); ++i) {
        FileResult r;
        r.path = files[i].path;
        r.size = files[i].size;
        results.push_back(r);
        const std::string dest = (std::filesystem::path(opt.out_dir) / files[i].path).string();
        std::error_code ec2;
        const auto st = std::filesystem::status(dest, ec2);
        const uint64_t have = std::filesystem::is_regular_file(st) ? uint64_t(std::filesystem::file_size(dest, ec2)) : 0;
        if (opt.skip_existing && have == files[i].size) {
            if (opt.verify_sha256 && have_sums) {
                std::string want;
                for (const auto& kv : sums) {
                    if (kv.second == files[i].path) { want = kv.first; break; }
                }
                if (!want.empty()) {
                    bool ok = false;
                    const std::string got = Sha256::hex_file(dest, &ok);
                    if (!ok || got != want) {
                        std::printf("[HF-PULL] size match but sha mismatch, redownloading %s\n",
                                    files[i].path.c_str());
                        std::filesystem::remove(dest, ec2);
                        todo.push_back(int(i));
                        continue;
                    }
                }
            }
            results[i].status = "skipped";
            skip_bytes += have;
            continue;
        }
        todo.push_back(int(i));
    }
    std::printf("[HF-PULL] to fetch: %zu files (%.2f GiB), skipped %zu files (%.2f GiB)\n",
                todo.size(),
                [&] { uint64_t b = 0; for (int i : todo) b += files[size_t(i)].size; return double(b) / 1073741824.0; }(),
                results.size() - todo.size(), double(skip_bytes) / 1073741824.0);

    // Flatten the selected files into fixed-size byte ranges.
    const uint64_t range_bytes = uint64_t(opt.range_mib) * 1024u * 1024u;
    std::vector<Job> jobs;
    std::vector<int> fds;
    fds.assign(files.size(), -1);
    for (int idx : todo) {
        const std::string dest = (std::filesystem::path(opt.out_dir) / files[size_t(idx)].path).string();
        std::filesystem::create_directories(std::filesystem::path(dest).parent_path(), ec);
        const int fd = ::open(dest.c_str(), O_WRONLY | O_CREAT, 0644);
        if (fd < 0) {
            std::fprintf(stderr, "cannot open %s: %s\n", dest.c_str(), std::strerror(errno));
            return 1;
        }
        if (files[size_t(idx)].size > 0) {
            if (::ftruncate(fd, off_t(files[size_t(idx)].size)) != 0) {
                std::fprintf(stderr, "ftruncate failed on %s\n", dest.c_str());
                return 1;
            }
        }
        fds[size_t(idx)] = fd;
        const uint64_t n = files[size_t(idx)].size;
        for (uint64_t s = 0; s < n; s += range_bytes) {
            Job j;
            j.file_idx = size_t(idx);
            j.start = s;
            j.end = std::min(n, s + range_bytes);
            jobs.push_back(j);
        }
    }
    std::printf("[HF-PULL] %zu range jobs across %d workers\n", jobs.size(), opt.workers);

    std::atomic<size_t> next_job{0};
    std::atomic<size_t> done_jobs{0};
    std::atomic<int> failed_jobs{0};
    std::mutex log_mu;
    std::vector<std::thread> pool;
    for (int w = 0; w < opt.workers; ++w) {
        pool.emplace_back([&]() {
            std::vector<uint8_t> buf;
            for (;;) {
                const size_t ji = next_job.fetch_add(1);
                if (ji >= jobs.size()) break;
                const Job j = jobs[ji];
                const RemoteFile& rf = files[j.file_idx];
                const size_t expect = size_t(j.end - j.start);
                if (expect == 0) { done_jobs.fetch_add(1); continue; }
                if (buf.size() < expect) buf.resize(expect);
                const std::string url = join_url(opt, rf.path);
                bool ok = curl_range(url, j.start, j.end, buf.data(), expect);
                if (ok) {
                    ssize_t w2 = ::pwrite(fds[j.file_idx], buf.data(), expect, off_t(j.start));
                    ok = (w2 == ssize_t(expect));
                }
                if (!ok) {
                    failed_jobs.fetch_add(1);
                    std::lock_guard<std::mutex> lk(log_mu);
                    std::fprintf(stderr, "[HF-PULL] range failed %s [%llu,%llu)\n", rf.path.c_str(),
                                 static_cast<unsigned long long>(j.start),
                                 static_cast<unsigned long long>(j.end));
                }
                done_jobs.fetch_add(1);
            }
        });
    }
    for (auto& t : pool) t.join();

    // Close descriptors, then verify sizes and (optionally) SHA-256.
    for (size_t i = 0; i < files.size(); ++i) {
        if (fds[i] >= 0) ::close(fds[i]);
    }
    uint64_t got_bytes = 0;
    int verified = 0, verify_fail = 0, size_fail = 0;
    for (size_t i = 0; i < files.size(); ++i) {
        const std::string dest = (std::filesystem::path(opt.out_dir) / files[i].path).string();
        std::error_code ec3;
        const uint64_t have = std::filesystem::is_regular_file(std::filesystem::status(dest, ec3))
                                  ? uint64_t(std::filesystem::file_size(dest, ec3)) : 0;
        if (have != files[i].size) {
            results[i].status = "size_mismatch";
            ++size_fail;
            continue;
        }
        got_bytes += have;
        if (results[i].status == "pending") results[i].status = "downloaded";
        if (opt.verify_sha256 && have_sums) {
            std::string want;
            for (const auto& kv : sums) {
                if (kv.second == files[i].path) { want = kv.first; break; }
            }
            if (want.empty()) {
                results[i].status = "downloaded_unlisted";
                continue;
            }
            bool ok = false;
            results[i].sha256 = Sha256::hex_file(dest, &ok);
            if (ok && results[i].sha256 == want) {
                ++verified;
            } else {
                results[i].status = "sha_mismatch";
                ++verify_fail;
            }
        }
    }

    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    const double mib_s = elapsed_s > 0.0 ? (double(got_bytes) / (1024.0 * 1024.0)) / elapsed_s : 0.0;
    std::printf("[HF-PULL] done in %.2f s, %.2f MiB/s, %d verified, %d sha mismatch, %d size mismatch, "
                "%d failed ranges\n",
                elapsed_s, mib_s, verified, verify_fail, size_fail, failed_jobs.load());

    if (!opt.json_out.empty()) {
        JsonValue root = JsonValue::make_object();
        root.set("repo", JsonValue(opt.repo));
        root.set("revision", JsonValue(opt.revision));
        root.set("out_dir", JsonValue(opt.out_dir));
        root.set("workers", JsonValue(int64_t(opt.workers)));
        root.set("range_mib", JsonValue(int64_t(opt.range_mib)));
        root.set("verify_sha256", JsonValue::make_bool(opt.verify_sha256));
        root.set("sha_sums_present", JsonValue::make_bool(have_sums));
        root.set("files_in_repo", JsonValue(int64_t(all.size())));
        root.set("repo_bytes", JsonValue(int64_t(repo_bytes)));
        root.set("files_selected", JsonValue(int64_t(files.size())));
        root.set("selected_bytes", JsonValue(int64_t(sel_bytes)));
        root.set("files_on_disk", JsonValue(int64_t(results.size())));
        root.set("bytes_on_disk", JsonValue(int64_t(got_bytes)));
        root.set("sha256_verified", JsonValue(int64_t(verified)));
        root.set("sha256_mismatch", JsonValue(int64_t(verify_fail)));
        root.set("size_mismatch", JsonValue(int64_t(size_fail)));
        root.set("failed_ranges", JsonValue(int64_t(failed_jobs.load())));
        root.set("elapsed_s", JsonValue(elapsed_s));
        root.set("mib_s", JsonValue(mib_s));
        JsonValue arr = JsonValue::make_array();
        for (const auto& r : results) {
            JsonValue e = JsonValue::make_object();
            e.set("path", JsonValue(r.path));
            e.set("size", JsonValue(int64_t(r.size)));
            e.set("status", JsonValue(r.status));
            e.set("sha256", JsonValue(r.sha256));
            arr.push(std::move(e));
        }
        root.set("files", std::move(arr));
        std::ofstream ofs(opt.json_out, std::ios::binary);
        if (!ofs) {
            std::fprintf(stderr, "cannot write receipt %s\n", opt.json_out.c_str());
            return 1;
        }
        ofs << root.dumps_compact() << "\n";
        std::printf("[HF-PULL] receipt written to %s\n", opt.json_out.c_str());
    }

    if (failed_jobs.load() != 0 || verify_fail != 0 || size_fail != 0) return 1;
    return 0;
}
