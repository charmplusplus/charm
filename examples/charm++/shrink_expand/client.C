// A CCS client that sends a rescale request (CCS handler "CkRescaleRequest")
// to PE 0 of a Charm++ program started with ++server (server.C is one) and
// prints the reply, a line that starts with CARRIED_OUT, SUPERSEDED,
// REFUSED or EXPIRED. The reply comes when the request is finished, which can take
// several load balancing steps; the client waits up to <timeout> seconds
// (default 600). The payload is described in the manual, section
// "No-restart rescale".
//
//   ./client <host> <port> rescale <target PEs> [<keep: one 0 or 1 per PE, or all> [timeout [give up after]]]
//   ./client <host> <port> raw <bytes> [timeout]
//   ./client <host> <port> quit
//
// rescale without a keep list, or with "all", keeps every PE. <give up after>
// is the number of seconds after which the rescale is too late. raw sends
// <bytes> zero bytes to CkRescaleRequest, a malformed payload (a test).
// Exits with 0 when a reply arrived, 1 otherwise.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "ccs-client.h"

static int usage(const char* prog)
{
  fprintf(stderr,
          "usage: %s <host> <port> rescale <target PEs> [<keep, e.g. 1101, or all> [timeout [give up after]]]\n"
          "       %s <host> <port> raw <bytes> [timeout]\n"
          "       %s <host> <port> quit\n",
          prog, prog, prog);
  return 2;
}

int main(int argc, char** argv)
{
  if (argc < 4) return usage(argv[0]);
  const char* cmd = argv[3];
  const char* handler = "CkRescaleRequest";
  std::vector<char> payload;
  int timeout = 600;
  CcsServer server;
  if (CcsConnect(&server, argv[1], atoi(argv[2]), NULL) == -1)
  {
    printf("client: cannot connect to %s:%s\n", argv[1], argv[2]);
    return 1;
  }
  const int numPes = CcsNumPes(&server);

  if (strcmp(cmd, "rescale") == 0 && argc >= 5)
  {
    // Two ints in network byte order, the target number of PEs and the
    // number of PEs, then one char per PE, nonzero for a PE that stays.
    const uint32_t head[2] = {htonl((uint32_t)atoi(argv[4])), htonl((uint32_t)numPes)};
    payload.resize(sizeof(head) + numPes, 1);
    memcpy(payload.data(), head, sizeof(head));
    if (argc >= 6 && strcmp(argv[5], "all") != 0)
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
    if (argc >= 8)
    {
      const uint32_t giveUp = htonl((uint32_t)atoi(argv[7]));
      payload.insert(payload.end(), (const char*)&giveUp, (const char*)&giveUp + sizeof(giveUp));
    }
  }
  else if (strcmp(cmd, "raw") == 0 && argc >= 5)
  {
    payload.resize(atoi(argv[4]), 0);
    if (argc >= 6) timeout = atoi(argv[5]);
  }
  else if (strcmp(cmd, "quit") == 0)
    handler = "quit";
  else
    return usage(argv[0]);

  CcsSendRequest(&server, handler, 0, (int)payload.size(), payload.data());
  int size = 0;
  void* reply = NULL;
  if (CcsRecvResponseMsg(&server, &size, &reply, timeout) < 0)
  {
    printf("client: no reply to %s within %d s\n", cmd, timeout);
    return 1;
  }
  if (size < 1)
  {
    printf("client: %s: empty reply (unknown handler or wrong PE)\n", cmd);
    return 1;
  }
  printf("client: %s: %.*s\n", cmd, size, (const char*)reply);
  free(reply);
  return 0;
}
