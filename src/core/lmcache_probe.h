#pragma once

// Task-35: bounded reachability probe used only for LMCache auto policy. It never sends the
// LMCache binary protocol and never blocks a request path; a missing service is detected quickly
// before backend configure (which has a long cache-operation timeout).

#include <cstdint>
#include <string>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <winsock2.h>
#    include <ws2tcpip.h>
#else
#    include <arpa/inet.h>
#    include <fcntl.h>
#    include <netdb.h>
#    include <sys/select.h>
#    include <sys/socket.h>
#    include <unistd.h>
#endif

namespace ninfer {

// Returns true only when a TCP connection to the endpoint (host:port) is established within
// timeout_ms. Non-tcp schemes cannot be probed this way and are allowed through to normal attach.
inline bool lmcache_tcp_probe(const std::string& endpoint, int timeout_ms, std::string& error) {
    if (endpoint.rfind("tcp://", 0) != 0) {
        error.clear();
        return true; // ipc:// or a custom scheme: let Bridge::open handle it
    }
    const std::string rest = endpoint.substr(6);
    std::string host, port;
    if (!rest.empty() && rest[0] == '[') {
        const auto end = rest.find(']');
        if (end == std::string::npos) {
            error = "invalid endpoint";
            return false;
        }
        host = rest.substr(1, end - 1);
        if (end + 2 > rest.size()) {
            error = "missing endpoint port";
            return false;
        }
        port = rest.substr(end + 2);
    } else {
        const auto colon = rest.rfind(':');
        if (colon == std::string::npos) {
            error = "missing endpoint port";
            return false;
        }
        host = rest.substr(0, colon);
        port = rest.substr(colon + 1);
    }
    if (host.empty() || port.empty()) {
        error = "invalid endpoint";
        return false;
    }
#if defined(_WIN32)
    WSADATA wsa{};
    static const int startup = WSAStartup(MAKEWORD(2, 2), &wsa);
    if (startup != 0) {
        error = "WSAStartup failed";
        return false;
    }
#endif
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* results = nullptr;
    if (getaddrinfo(host.c_str(), port.c_str(), &hints, &results) != 0 || results == nullptr) {
        error = "endpoint resolve failed";
        return false;
    }
    bool connected = false;
    for (auto* ai = results; ai != nullptr && !connected; ai = ai->ai_next) {
#if defined(_WIN32)
        SOCKET s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s == INVALID_SOCKET) continue;
        u_long nonblock = 1;
        (void)ioctlsocket(s, FIONBIO, &nonblock);
#else
        int s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s < 0) continue;
        const int flags = fcntl(s, F_GETFL, 0);
        (void)fcntl(s, F_SETFL, flags | O_NONBLOCK);
#endif
        const int rc = connect(s, ai->ai_addr, static_cast<int>(ai->ai_addrlen));
        if (rc == 0) {
            connected = true;
        } else {
#if defined(_WIN32)
            const bool in_progress = WSAGetLastError() == WSAEWOULDBLOCK;
#else
            const bool in_progress = errno == EINPROGRESS;
#endif
            if (in_progress) {
                fd_set wf;
                FD_ZERO(&wf);
                FD_SET(s, &wf);
                timeval tv{};
                tv.tv_sec = timeout_ms / 1000;
                tv.tv_usec = (timeout_ms % 1000) * 1000;
                if (select(static_cast<int>(s) + 1, nullptr, &wf, nullptr, &tv) > 0) {
                    int soerr = 0;
#if defined(_WIN32)
                    int len = sizeof(soerr);
#else
                    socklen_t len = sizeof(soerr);
#endif
                    if (getsockopt(s, SOL_SOCKET, SO_ERROR,
                                   reinterpret_cast<char*>(&soerr), &len) == 0 &&
                        soerr == 0) {
                        connected = true;
                    }
                }
            }
        }
#if defined(_WIN32)
        closesocket(s);
#else
        close(s);
#endif
    }
    freeaddrinfo(results);
    if (!connected) error = "tcp probe failed";
    return connected;
}

} // namespace ninfer
