"""TCP relay that stands for the node's network link; shared by the system test and the demo."""
import socket
import threading


class LinkProxy(threading.Thread):
    """TCP relay that can be switched off: open connections are reset, new ones refused."""

    def __init__(self, listen, target):
        super().__init__(daemon=True)
        self.listen, self.target = listen, target
        self.up = True
        self.conns = []
        self.lock = threading.Lock()

    def run(self):
        srv = socket.create_server(("0.0.0.0", self.listen))
        while True:
            c, _ = srv.accept()
            if not self.up:
                c.close()
                continue
            try:
                u = socket.create_connection(("127.0.0.1", self.target))
            except OSError:
                c.close()
                continue
            with self.lock:
                self.conns += [c, u]
            for a, b in ((c, u), (u, c)):
                threading.Thread(target=self._pipe, args=(a, b), daemon=True).start()

    @staticmethod
    def _pipe(a, b):
        try:
            while True:
                d = a.recv(65536)
                if not d:
                    break
                b.sendall(d)
        except OSError:
            pass
        for s in (a, b):
            try:
                s.close()
            except OSError:
                pass

    def cut(self):
        self.up = False
        with self.lock:
            for s in self.conns:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                    s.close()
                except OSError:
                    pass
            self.conns = []

    def restore(self):
        self.up = True
