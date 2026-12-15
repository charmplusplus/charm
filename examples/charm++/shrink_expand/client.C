// A CCS client that sends a rescale request to a Charm++ program started with
// ++server (server.C is one) and prints the reply, a line that starts with
// CARRIED_OUT, SUPERSEDED or REFUSED. The reply comes when the request is
// finished, which can take several load balancing steps; the client waits up
// to <timeout> seconds (default 600). The payloads are described in the
// manual, section "No-restart rescale".
//
//   ./client <host> <port> [-pe P] realloc <target PEs> [timeout]
//   ./client <host> <port> [-pe P] set_bitmap <target PEs> [<keep: one 0 or 1 per PE> [timeout]]
//   ./client <host> <port> quit
//
// -pe sends the request to PE P instead of PE 0, which refuses it (a test).
// Exits with 0 when a reply arrived, 1 otherwise.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "ccs-client.h"

static int usage(const char* prog)
{
  fprintf(stderr,
          "usage: %s <host> <port> [-pe P] realloc <target PEs> [timeout]\n"
          "       %s <host> <port> [-pe P] set_bitmap <target PEs> [<keep, e.g. 1101> [timeout]]\n"
          "       %s <host> <port> quit\n",
          prog, prog, prog);
  return 2;
}

int main(int argc, char** argv)
{
  if (argc < 4) return usage(argv[0]);
  CcsServer server;
  if (CcsConnect(&server, argv[1], atoi(argv[2]), NULL) == -1)
  {
    printf("client: cannot connect to %s:%s\n", argv[1], argv[2]);
    return 1;
  }
  int pe = 0;
  if (strcmp(argv[3], "-pe") == 0 && argc >= 6)
  {
    pe = atoi(argv[4]);
    argv += 2;
    argc -= 2;
  }
  const char* cmd = argv[3];
  const int numPes = CcsNumPes(&server);
  std::vector<char> payload;
  int timeout = 600;

  if (strcmp(cmd, "realloc") == 0 && argc >= 5)
  {
    // One int: the target number of PEs.
    const int target = atoi(argv[4]);
    payload.resize(sizeof(int));
    memcpy(payload.data(), &target, sizeof(int));
    if (argc >= 6) timeout = atoi(argv[5]);
  }
  else if (strcmp(cmd, "set_bitmap") == 0 && argc >= 5)
  {
    // Two ints, the target number of PEs and the number of PEs, then one
    // char per PE, nonzero for a PE that stays.
    const int head[2] = {atoi(argv[4]), numPes};
    payload.resize(sizeof(head) + numPes, 1);
    memcpy(payload.data(), head, sizeof(head));
    if (argc >= 6)
    {
      if ((int)strlen(argv[5]) != numPes)
      {
        printf("client: the keep list has %d entries, the job has %d PEs\n",
               (int)strlen(argv[5]), numPes);
        return 1;
      }
      for (int pe = 0; pe < numPes; pe++) payload[sizeof(head) + pe] = argv[5][pe] != '0';
    }
    if (argc >= 7) timeout = atoi(argv[6]);
  }
  else if (strcmp(cmd, "quit") != 0)
    return usage(argv[0]);

  CcsSendRequest(&server, cmd, pe, (int)payload.size(), payload.data());
  int size = 0;
  void* reply = NULL;
  if (CcsRecvResponseMsg(&server, &size, &reply, timeout) < 0 || size < 1)
  {
    printf("client: no reply to %s within %d s\n", cmd, timeout);
    return 1;
  }
  printf("client: %s: %.*s\n", cmd, size, (const char*)reply);
  free(reply);
  return 0;
}
