from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import random

class MockHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.end_headers()
        
        # Simulate different C failures randomly
        r = random.random()
        if r < 0.25:
            # Syntax error
            code = "void f() { printf('Missing semicolon') }"
            testbench = "extern void f(); int main() { f(); return 0; }"
        elif r < 0.5:
            # ASAN heap overflow
            code = "#include <stdlib.h>\nvoid f() { char *p = malloc(10); p[10] = 'x'; free(p); }"
            testbench = "extern void f(); int main() { f(); return 0; }"
        elif r < 0.75:
            # UBSAN signed overflow
            code = "int f() { int a = 2147483647; a += 1; return a; }"
            testbench = "extern int f(); int main() { return f() > 0 ? 0 : 1; }"
        else:
            # Reasoning gate
            code = "void f() {}"
            testbench = "extern void f(); int main() { f(); return 0; }"
            reasoning = "No citations here, I just guessed."
            
        res = {
            "output": {
                "instruction": "Mock generated instruction",
                "code": code,
                "testbench": testbench,
                "reasoning": "Standard reference: 6.5.6" if r < 0.75 else "None",
                "brief": "This is a mock research brief.",
                "root_cause": "The mock server always breaks C."
            }
        }
        self.wfile.write(json.dumps(res).encode())

if __name__ == '__main__':
    server = HTTPServer(('127.0.0.1', 3001), MockHandler)
    print('Starting mock server on port 3001')
    server.serve_forever()
