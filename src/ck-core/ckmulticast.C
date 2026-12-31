/*
 *  Charm++ support for array section multicast and reduction
 *
 *  written by Gengbin Zheng,   gzheng@uiuc.edu
 *  on 12/2001
 *
 *  features:
 *     using a spanning tree (factor defined in CkSectionID)
 *     support pipelining via fragmentation  (SPLIT_MULTICAST)
 *     support *any-time* migration, spanning tree will be rebuilt automatically
 * */

#include "charm++.h"
#include "envelope.h"
#include "register.h"

#include "ckmulticast.h"
#include "spanningTree.h"
#include "XArraySectionReducer.h"
#include "ckrescale.h"

#include <algorithm>
#include <map>
#include <vector>
#include <unordered_map>

#define DEBUGF(x)  // CkPrintf x;

// turn on or off fragmentation in multicast
#define SPLIT_MULTICAST  1

// maximum number of fragments into which a message can be broken
// NOTE: CkReductionMsg::{nFrags,fragNo} and sectionRedInfo::npProcessed are int8_t,
//       which has a maximum value of 127.
#define MAXFRAGS 100

typedef CkQ<multicastGrpMsg *> multicastGrpMsgBuf;
typedef std::vector<CkArrayIndex> arrayIndexList;
typedef std::vector<int> groupPeList;
typedef std::vector<CkSectionInfo> sectionIdList;
typedef std::vector<CkReductionMsg *> reductionMsgs;
typedef CkQ<int> PieceSize;
typedef std::vector<CmiUInt8> ObjKeyList;
typedef unsigned char byte;

/** Information about the status of reductions proceeding along a given section
 *
 * An instance of this class is stored in every mCastEntry object making it possible
 * to track redn operations on a per section basis all along the spanning tree.
 */
class sectionRedInfo {
    public:
        /// Number of local array elements which have contributed a given fragment
        int lcount [MAXFRAGS];
        /// Number of child vertices (NOT array elements) that have contributed a given fragment
        int ccount [MAXFRAGS];
        /// The total number of array elements that have contributed so far to a given fragment
        int gcount [MAXFRAGS];
        /// The number of fragments processed so far
        int8_t npProcessed;
        /// User callback
        CkCallback *storedCallback;
        /// User reduction client function
        redClientFn storedClient;
        /// User provided data for the redn client function
        void *storedClientParam;
        /// Reduction sequence number
        int redNo;
        /// Root only: a fragment of this reduction was completed by
        /// contributions that did not all come through this tree
        int8_t mixed;
        /// Messages for this reduction
        reductionMsgs  msgs [MAXFRAGS];
        /// Messages of future reductions
        reductionMsgs futureMsgs;

    public:
        sectionRedInfo(): npProcessed(0),
                         storedCallback(NULL),
                         storedClient(NULL), storedClientParam(NULL),
                         redNo(0), mixed(0) {
            for (int8_t i=0; i<MAXFRAGS; i++)
                lcount [i] = ccount [i] = gcount [i] = 0;
        }
};

/// cookie status
#define COOKIE_NOTREADY 0
#define COOKIE_READY    1
#define COOKIE_OLD      2




class mCastPacket {
public:
  CkSectionInfo cookie;
  int offset;
  int n;
  std::vector<char> data;
  int seqno;
  int count;
  int totalsize;

  mCastPacket(CkSectionInfo &_cookie, int _offset, int _n, char *_d, int _s, int _c, int _t):
              cookie(_cookie), offset(_offset), n(_n), data(_d, _d+_n), seqno(_s), count(_c), totalsize(_t) {}
};

typedef CkQ<mCastPacket *> multicastGrpPacketBuf;



/// First word of an mCastEntry and of an mCastRoot, to tell which of the two
/// a cookie names.
#define MCAST_ENTRY_TAG 0x6d43456e
#define MCAST_ROOT_TAG  0x6d43526f

/// Cookie for an array section 
class mCastEntry 
{
    public:
        int tag = MCAST_ENTRY_TAG;
        /// Array ID 
        CkArrayID     aid;
        /// Spanning tree parent
        CkSectionInfo parentGrp;
        /// List of direct children
        sectionIdList children;
        /// branching factor for spanning tree
        int bfactor;
        /// Number of direct children
        int numChild;
        /// List of all tree member array indices (Only useful on the tree root)
        arrayIndexList allElem;
        /// List of all tree member PE's (Only useful on the tree root (for group sections))
        groupPeList allGrpElem;
        /// List of array elements on local PE
        arrayIndexList localElem;
        /// List of group elements on local PE(either 0 or 1 elems)
        bool localGrpElem;
        /// Should always be myPE
        int pe;
        /// Section ID of the root
        CkSectionInfo rootSid;
        /// The section's name (mCastRoot)
        int secHome = -1;
        void *secName = NULL;
        multicastGrpMsgBuf msgBuf;
        /// Buffer storing the pending packets
        multicastGrpPacketBuf packetBuf;
        /// For multicast packetization
        char *asm_msg;
        int   asm_fill;
        /// Linked list of entries on the same processor
        mCastEntry *oldc, *newc;
        // for reduction
        sectionRedInfo red;
        //
        char needRebuild;
        /// Messages that arrived at this entry, multicasts handed to it as a
        /// root, and messages sent to each child (same order as children).
        /// A child counts multicasts, teardown and updateRedNo. An old tree
        /// is freed only when every message sent to it has arrived.
        int received, injected;
        std::vector<int> sentToChild;
        /// Messages this entry will have received when it may be freed;
        /// -1 until freeup sets it
        int expected;
        char freeRequested;
    private:
        char flag;
	char grpSec;
    public:
        mCastEntry(CkArrayID _aid): aid(_aid), numChild(0), localGrpElem(0), asm_msg(NULL),
                   asm_fill(0), oldc(NULL), newc(NULL), needRebuild(0), received(0), injected(0),
                   expected(-1), freeRequested(0), flag(COOKIE_NOTREADY), grpSec(0) {}
        mCastEntry(CkGroupID _gid): aid(_gid), numChild(0), localGrpElem(0), asm_msg(NULL),
                   asm_fill(0), oldc(NULL), newc(NULL), needRebuild(0), received(0), injected(0),
                   expected(-1), freeRequested(0), flag(COOKIE_NOTREADY), grpSec(1) {}
        mCastEntry(mCastEntry *);
        /// Check if this tree is only a branch and has a parent
        inline int hasParent() { return parentGrp.get_val()?1:0; }
        /// Is this tree obsolete?
        inline int isObsolete() { return (flag == COOKIE_OLD); }
        /// Make the current tree obsolete
        inline void setObsolete() { flag=COOKIE_OLD; }
        /// Check if this (branch of the) tree is ready for use
        inline int notReady() { return (flag == COOKIE_NOTREADY); }
        /// Mark this (branch of the) tree as ready for use
        inline void setReady() { flag=COOKIE_READY; }
        /// Is this a group section
        inline int isGrpSec() {  return grpSec; }
        inline int getNumLocalElems(){
            return (isGrpSec()? localGrpElem : localElem.size());
        }
	inline void setLocalGrpElem() { localGrpElem = 1; }
        inline int getNumAllElems(){
            return (isGrpSec()? allGrpElem.size() : allElem.size());
        }
        /// Increment the reduction number across the whole linked list of cookies
        inline void incReduceNo() {
            red.redNo ++;
            for (mCastEntry *next = newc; next; next=next->newc) 
                next->red.redNo++;
        }
        /// Get a handle on the array ID this tree is a member of
        inline CkArrayID getAid() const { return aid; }
        inline void print() {
            CmiPrintf("[%d] mCastEntry: %p, numChild: %d pe: %d flag: %d asm_msg:%p asm_fill:%d\n", CkMyPe(), (void *)this, numChild, pe, flag, (void *)asm_msg, asm_fill);
        }
};




/// A section's record on its home PE, where the section was registered and
/// where its root stays. A section proxy's cookie names the record, not an
/// entry, so the proxy and its copies stay valid when the tree is rebuilt
/// (doc/internals/section-trees.md). Never freed.
struct mCastRoot {
  int tag = MCAST_ROOT_TAG;
  /// The section's current root entry, never obsolete
  mCastEntry *cur;
  /// The warning about contributions made with a copy of this cookie was printed
  bool warned = false;
  /// A sub-section of a cross-array section: the section's final reducer,
  /// and the stored callback its sub-section roots share, which deposits a
  /// sub-section's result with the reducer. Else NULL.
  ck::impl::XArraySectionReducer *xred = NULL;
  CkCallback *xcb = NULL;
  /// The section's name, in its proxies' cookies: the first home PE's number
  /// at the start of the run (homeName) and the record's address there
  int home;
  void *name;
  mCastRoot(mCastEntry *e, int h, void *n = NULL): cur(e), home(h), name(n ? n : this) {}
};

/// After a rescale that changed the PEs: for each number that a process of this
/// run has had (_ckRescaleStartNode), the PE that has its sections now. Empty
/// before: a name is a PE. A process that can rescale has one PE.
static std::vector<int> sectionHomes;

/// The tree entries on this PE, by section name, of the trees built at the end
/// of the last rescale that removed PEs, for the cookies the members had then
static std::map<std::pair<int, void *>, mCastEntry *> treeEntries;
/// The trees of sections homed here that are being built there
static int rescaleTrees = 0;

static int homeName() { return sectionHomes.empty() ? CkMyPe() : _ckRescaleStartNode(); }
static int homePe(const CkSectionInfo &s) { return sectionHomes.empty() ? s.pe : sectionHomes.at(s.pe); }

/// Give the sub-sections recs of one cross-array section their final reducer.
/// Neither object is freed: a section is never destroyed. The callback runs on
/// this PE.
static void makeXReducer(const std::vector<mCastRoot *> &recs)
{
  ck::impl::XArraySectionReducer *red = new ck::impl::XArraySectionReducer((int)recs.size());
  CkCallback *cb = new CkCallback(ck::impl::processSectionContribution, red);
  for (mCastRoot *rec : recs) {
    rec->xred = red;
    rec->xcb = cb;
    delete rec->cur->red.storedCallback;
    rec->cur->red.storedCallback = cb;
  }
}

/// p, on this PE, must be a root record: what was given a section proxy's cookie
static inline void checkRoot(void *p, const char *what)
{
  int tag = *(int *)p;
  if (tag == MCAST_ENTRY_TAG)
    CkAbort("CkMulticastMgr %s was given a cookie from CkGetSectionInfo; use the section "
            "proxy's cookie", what);
  if (tag != MCAST_ROOT_TAG)
    CkAbort("CkMulticastMgr %s: the cookie does not name a section registered with "
            "CkMulticastMgr", what);
}

/// p, on this PE, must be a tree entry
static inline void checkEntry(void *p, const char *what)
{
  if (*(int *)p != MCAST_ENTRY_TAG)
    CkAbort("CkMulticastMgr %s: the cookie does not name a section tree entry", what);
}

/// The cookie the tree uses for an entry on this PE
static inline CkSectionInfo entryCookie(mCastEntry *e)
{
  CkSectionInfo c(CkMyPe(), e, 0, e->getAid());
  c.home = e->secHome;
  c.name = e->secName;
  return c;
}

/// Make c the proxy cookie of a section whose home is this PE, with root entry
void CkMulticastMgr::setProxyCookie(CkSectionInfo &c, mCastEntry *entry)
{
  c.get_aid() = entry->getAid();
  homes.push_back(new mCastRoot(entry, homeName()));
  entry->secHome = homes.back()->home;
  entry->secName = homes.back()->name;
  c.get_val() = homes.back();
  c.epoch = _ckSectionEpoch;
  c.get_pe() = homeName();
  // Members may contribute with copies of this cookie (recvRedMsg)
  c.get_redNo() = 0;
}

/// A cookie the program passes in must not be empty (never delegated, or
/// emptied by a restart from disk)
void CkMulticastMgr::checkCookie(const CkSectionInfo &s, const char *what)
{
  if (s.val == NULL)
    CkAbort("CkMulticastMgr %s: the section cookie is empty [combo P45]. A section proxy is delegated "
            "before it is used (ckSectionDelegate, or ckAutoDelegate() for a section its "
            "array delegates automatically) and must be delegated again after a restart "
            "from disk; a member takes its cookie from a multicast (CkGetSectionInfo) "
            "before it contributes, or, in a section that only reduces, a new copy of the "
            "delegated-again proxy's cookie.", what);
}

/// On its home PE: the record of the section named (home, name)
mCastRoot *CkMulticastMgr::findRecord(int home, void *name, const char *what)
{
  if (home == homeName()) {
    checkRoot(name, what);
    return (mCastRoot *)name;
  }
  auto it = inherited.find(std::make_pair(home, name));
  if (it == inherited.end())
    CkAbort("CkMulticastMgr %s: PE %d has no section registered by process %d of this run with "
            "this cookie", what, CkMyPe(), home);
  return it->second;
}

/// The record proxy cookie s names if this PE is the section's home, else NULL
mCastRoot *CkMulticastMgr::homeRecord(const CkSectionInfo &s, const char *what)
{
  checkCookie(s, what);
  return homePe(s) == CkMyPe() ? findRecord(s.pe, s.val, what) : NULL;
}

/// The record behind proxy cookie s, for a call valid only on the section's home PE
mCastRoot *CkMulticastMgr::localRecord(const CkSectionInfo &s, const char *what)
{
  mCastRoot *rec = homeRecord(s, what);
  if (rec == NULL)
    CkAbort("CkMulticastMgr %s: called on PE %d, but the section's home is PE %d",
            what, CkMyPe(), homePe(s));
  return rec;
}




class cookieMsg: public CMessage_cookieMsg {
public:
  CkSectionInfo cookie;
public:
  cookieMsg() {};
  cookieMsg(CkSectionInfo m): cookie(m) {};
};




/**
 * Multicast tree setup message.
 * Message is directed to a set of PEs with the purpose of building a spanning
 * tree of them.
 */
class multicastSetupMsg: public CMessage_multicastSetupMsg {
public:
  /**
   * number of PEs in this subtree
   */
  int  nIdx;
  /**
   * for array sections: list of array section elements in this subtree
   * for group sections: NULL
   */
  CkArrayIndex *arrIdx;
  /**
   * for array sections:
   * peElems contains list of PEs that are in this subtree, and
   * for each PE, the index to its array section elements, i.e:
   * peElems[2*i] is the i-th PE
   * peElems[2*i+1] is the index in arrIdx of the first element in i-th PE
   *
   * for group sections: list of PEs in this subtree
   */
  int *peElems;
  CkSectionInfo parent;
  CkSectionInfo rootSid;
  int redNo;
  /// Built at the end of a rescale: old cookies of the members take this tree's entries
  bool forOldCookies;
  int forGrpSec(){
    CkAssert(nIdx);
    return ((void *)arrIdx == (void *)peElems);
  }
  int bfactor;
};




/// message send in spanning tree
class multicastGrpMsg: public CkMcastBaseMsg, public CMessage_multicastGrpMsg {
};


extern void CkPackMessage(envelope **pEnv);
extern void CkUnpackMessage(envelope **pEnv);



void _ckMulticastInit(void)
{
/*
  CkDisableTracing(CkIndex_CkMulticastMgr::recvMsg(0));
  CkDisableTracing(CkIndex_CkMulticastMgr::recvRedMsg(0));
*/
}


mCastEntry::mCastEntry (mCastEntry *old): 
  numChild(0), localGrpElem(0), oldc(NULL), newc(NULL), received(0), injected(0), expected(-1), freeRequested(0),
  flag(COOKIE_NOTREADY), grpSec(old->isGrpSec())
{
  aid = old->aid;
  parentGrp = old->parentGrp;
  allElem = old->allElem;
  allGrpElem = old->allGrpElem;
  bfactor = old->bfactor;
  pe = old->pe;
  secHome = old->secHome;
  secName = old->secName;
  red.storedCallback = old->red.storedCallback;
  red.storedClient = old->red.storedClient;
  red.storedClientParam = old->red.storedClientParam;
  red.redNo = old->red.redNo;
  needRebuild = 0;
  asm_msg = NULL;
  asm_fill = 0;
}



void CkMulticastMgr::setSection(CkSectionInfo &_id, CkArrayID aid, CkArrayIndex *al, int n)
{
    setSection(_id, aid, al, n, dfactor);
}

void CkMulticastMgr::setSection(CkSectionInfo &_id, CkArrayID aid, CkArrayIndex *al, int n, int factor)
{
    // Create a multicast entry
    mCastEntry *entry = keepEntry(new mCastEntry(aid));
    // Push all the section member indices into the entry
    entry->allElem.resize(n);
    for (int i=0; i<n; i++) {
        entry->allElem[i] = al[i];
    }
    entry->bfactor = factor;
    setProxyCookie(_id, entry);
    initCookie(entry);
}




void CkMulticastMgr::setSection(CkSectionInfo &id)
{
  (void)id;
  CkAbort("CkMulticastMgr::setSection(CkSectionInfo &) is not supported: the section's tree "
          "is built when the section is registered (ckSectionDelegate, or setSection with "
          "the member list)");
}




/// @warning: This is deprecated
void CkMulticastMgr::setSection(CProxySection_ArrayElement &proxy)
{
  CkArrayID aid = proxy.ckGetArrayID();
  CkSectionInfo &_id = proxy.ckGetSectionInfo();

  mCastEntry *entry = keepEntry(new mCastEntry(aid));

  const CkArrayIndex *al = proxy.ckGetArrayElements();
  entry->allElem.resize(proxy.ckGetNumElements());
  for (int i=0; i<proxy.ckGetNumElements(); i++) {
    entry->allElem[i] = al[i];
  }
  if(proxy.ckGetBfactor() == USE_DEFAULT_BRANCH_FACTOR)
    entry->bfactor = dfactor;
  else
    entry->bfactor = proxy.ckGetBfactor();
  setProxyCookie(_id, entry);
  initCookie(entry);
}




/// Does nothing: a section's root stays on its home PE. Kept for source compatibility.
void CkMulticastMgr::resetSection(CProxySection_ArrayBase &proxy)
{
  (void)proxy;
}

/// Fill entry with the section's members and make the section cookie name a new root record for it
void CkMulticastMgr::prepareCookie(mCastEntry *entry, CkSectionID &sid, const CkArrayIndex *al, int count, CkArrayID aid)
{
  entry->allElem.resize(count);
  for (int i=0; i<count; i++) {
    entry->allElem[i] = al[i];
  }
  if(sid.bfactor == USE_DEFAULT_BRANCH_FACTOR)
    entry->bfactor = dfactor;
  else
    entry->bfactor = sid.bfactor;

  setProxyCookie(sid._cookie, entry);
}


/// similar to prepareCookie, but for group sections
void CkMulticastMgr::prepareGrpCookie(mCastEntry *entry, CkSectionID &sid, const int *pelist, int count, CkGroupID gid)
{
  entry->allGrpElem.resize(count);
  for (int i=0; i<count; i++) {
    entry->allGrpElem[i] = pelist[i];
  }

  if(sid.bfactor == USE_DEFAULT_BRANCH_FACTOR)
    entry->bfactor = dfactor;
  else
    entry->bfactor = sid.bfactor;

  setProxyCookie(sid._cookie, entry);
  DEBUGF(("[%d]In prepareGrpCookie: entry: %p, entry->isGrpSec(): %d\n", CkMyPe(), entry, entry->isGrpSec()));
  CkAssert(entry->isGrpSec());
}


// this is used
void CkMulticastMgr::initDelegateMgr(CProxy *cproxy, int opts)
{
  if(opts == GROUP_SECTION_PROXY){
      initGrpDelegateMgr((CProxySection_Group *) cproxy, opts);
      return;
  }

  CProxySection_ArrayBase *proxy = (CProxySection_ArrayBase *)cproxy;
  int numSubSections = proxy->ckGetNumSubSections();
  std::vector<mCastRoot *> recs;
  for (int i=0; i<numSubSections; i++)
  {
      CkArrayID aid = proxy->ckGetArrayIDn(i);
      mCastEntry *entry = keepEntry(new mCastEntry(aid));
      CkSectionID *sid = &( proxy->ckGetSectionID(i) );
      const CkArrayIndex *al = proxy->ckGetArrayElements(i);
      prepareCookie(entry, *sid, al, proxy->ckGetNumElements(i), aid);
      recs.push_back((mCastRoot *)sid->_cookie.get_val());
      initCookie(entry);
  }
  // A cross-array section reduces per sub-section and then over them.
  if (numSubSections > 1) makeXReducer(recs);
}


//similar to initDelegateMgr, but for groupsections
void CkMulticastMgr::initGrpDelegateMgr(CProxySection_Group *proxy, int opts)
{
  int numSubSections = proxy->ckGetNumSections();
  std::vector<mCastRoot *> recs;
  for (int i=0; i<numSubSections; i++)
  {
      CkGroupID gid = proxy->ckGetGroupIDn(i);
      mCastEntry *entry = keepEntry(new mCastEntry(gid));
      CkSectionID *sid = &( proxy->ckGetSectionID(i) );
      const int *pelist = proxy->ckGetElements(i);
      prepareGrpCookie(entry, *sid, pelist, proxy->ckGetNumElements(i), gid);
      recs.push_back((mCastRoot *)sid->_cookie.get_val());
      initGrpCookie(entry);
  }
  // A section over several groups reduces per group and then over them.
  if (numSubSections > 1) makeXReducer(recs);
}


/// Build entry's tree over pes, the PEs of its members, or over their last
/// known PEs if pes is NULL.
void CkMulticastMgr::initCookie(mCastEntry *entry, const std::vector<int> *pes)
{
  CkSectionInfo s = entryCookie(entry);
  const int n = entry->allElem.size();
  DEBUGF(("init: %d elems %p at %f\n", n, s.get_val(), CkWallTimer()));
  // might want to consider using unordered_map, but some spanning tree
  // algorithms could rely on initial list of PEs being ordered
  std::map<int, std::vector<int>> elemBins;
  CkArray *array = CProxy_ArrayBase(s.get_aid()).ckLocalBranch();
  for (int i=0; i < n; i++) {
    int ape = pes ? (*pes)[i] : array->lastKnown(entry->allElem[i]);
    CmiAssert(ape >=0 && ape < CkNumPes());
    elemBins[ape].push_back(i);
  }
  // Create and initialize a setup message
  multicastSetupMsg *msg = new (n, (elemBins.size()+1)*2, 0) multicastSetupMsg;
  msg->forOldCookies = pes != NULL;
  msg->nIdx = elemBins.size();
  msg->parent = CkSectionInfo(entry->getAid());
  msg->rootSid = s;
  msg->redNo = entry->red.redNo;
  msg->bfactor = entry->bfactor;
  int cntElems=0, idx=0;
  for (std::map<int, std::vector<int> >::iterator itr = elemBins.begin();
       itr != elemBins.end(); ++itr) {
    msg->peElems[idx++] = itr->first;
    msg->peElems[idx++] = cntElems;
    std::vector<int> &elems = itr->second;
    for (int j=0; j < elems.size(); j++) {
      msg->arrIdx[cntElems++] = entry->allElem[elems[j]];
    }
  }
  msg->peElems[idx++] = -1;
  msg->peElems[idx] = cntElems;
  // Trigger the spanning tree build
  CProxy_CkMulticastMgr  mCastGrp(thisgroup);
  mCastGrp[CkMyPe()].setup(msg);
}


//similar to initCookie, but for group section
void CkMulticastMgr::initGrpCookie(mCastEntry *entry)
{
   CkSectionInfo s = entryCookie(entry);
   int n = entry->allGrpElem.size();
   DEBUGF(("init: %d elems %p\n", n, s.get_val()));
   // Create and initialize a setup message
   multicastSetupMsg *msg = new (0, n, 0) multicastSetupMsg;
   DEBUGF(("[%d] initGrpCookie: msg->arrIdx: %p\n", CkMyPe(), msg->arrIdx));
   msg->forOldCookies = false;
   msg->nIdx = n;
   msg->parent = CkSectionInfo(entry->getAid());
   msg->rootSid = s;
   msg->redNo = entry->red.redNo;
   msg->bfactor = entry->bfactor;
   // Fill the message with the section member indices and their last known locations
   for (int i=0; i<n; i++) {
     msg->peElems[i] = entry->allGrpElem[i];
   }
   // Trigger the spanning tree build
   CProxy_CkMulticastMgr  mCastGrp(thisgroup);
   mCastGrp[CkMyPe()].setup(msg);
}




/// Mark sect obsolete, send its buffered contributions to rootSid, and tear
/// down its children. Every message to a child entry except freeup is counted
/// (doc/internals/section-trees.md).
void CkMulticastMgr::obsoleteTree(mCastEntry *sect)
{
    sect->setObsolete();
    releaseBufferedReduceMsgs(sect);
    CProxy_CkMulticastMgr mp(thisgroup);
    for (size_t i=0; i<sect->children.size(); i++) {
        mp[sect->children[i].get_pe()].teardown(sect->children[i]);
        sect->sentToChild[i]++;
    }
}

/// Sent only by a parent to a child entry; roots use obsoleteTree directly.
void CkMulticastMgr::teardown(CkSectionInfo cookie)
{
    mCastEntry *sect = (mCastEntry *)cookie.get_val();
    CkAssert(sect->hasParent());
    obsoleteTree(sect);
    delivered(sect);  // last: may free sect
}




/// expected is the number of counted messages the parent sent to this entry,
/// or -1 for a root, which counted the multicasts handed to it itself. The
/// entry, and the chain of older roots behind it on this PE, are freed once
/// that many have arrived (tryFree).
void CkMulticastMgr::freeup(CkSectionInfo cookie, int expected)
{
  mCastEntry *sect = (mCastEntry *)cookie.get_val();
  while (sect)
  {
      mCastEntry *oldc = sect->oldc;
      sect->expected = expected < 0 ? sect->injected : expected;
      sect->freeRequested = 1;
      tryFree(sect);
      sect = oldc;
  }
}

/// Free an old entry when nothing more will arrive for it: the count, not the
/// order of freeup, covers the counted messages in flight. The children get
/// their counts only now, when this entry's sends are done.
void CkMulticastMgr::tryFree(mCastEntry *sect)
{
  if (sect->received < sect->expected) return;
  CkAssert(sect->received == sect->expected);
  CProxy_CkMulticastMgr mp(thisgroup);
  for (int i=0; i<sect->children.size(); i++)
      mp[ sect->children[i].get_pe() ].freeup(sect->children[i], sect->sentToChild[i]);
  DEBUGF(("[%d] Free up on %p\n", CkMyPe(), sect));
  entries.erase(sect);
  auto it = treeEntries.find(std::make_pair(sect->secHome, sect->secName));
  if (it != treeEntries.end() && it->second == sect) treeEntries.erase(it);
  delete sect;
}


typedef std::vector<int>::iterator TreeIterator;

void CkMulticastMgr::setup(multicastSetupMsg *msg)
{
    mCastEntry *entry;
    CkArrayID aid = msg->rootSid.get_aid();
    if (msg->parent.get_pe() == CkMyPe()) 
      entry = (mCastEntry *)msg->rootSid.get_val(); //sid.val;
    else{
      if(msg->forGrpSec())
        entry = keepEntry(new mCastEntry((CkGroupID) aid));
      else
        entry = keepEntry(new mCastEntry(aid));
    } 
    entry->aid = aid;
    entry->pe = CkMyPe();
    entry->rootSid = msg->rootSid;
    entry->secHome = msg->rootSid.home;
    entry->secName = msg->rootSid.name;
    if (msg->forOldCookies) treeEntries[std::make_pair(entry->secHome, entry->secName)] = entry;
    entry->parentGrp = msg->parent;
    int factor = entry->bfactor = msg->bfactor;

    DEBUGF(("[%d] setup: %p redNo: %d => %d with %d elems, grpSec: %d, factor: %d\n", CkMyPe(), entry, entry->red.redNo, msg->redNo, msg->nIdx, entry->isGrpSec(), factor));
    /// A root's number can pass the one initCookie put in this message: a
    /// reduction client called inline can rebuild the tree before incReduceNo.
    /// The children get the root's number through msg.
    if (msg->parent.get_pe() == CkMyPe() && entry->red.redNo > msg->redNo)
      msg->redNo = entry->red.redNo;
    entry->red.redNo = msg->redNo;

    const int numpes = msg->nIdx;
    std::unordered_map<int, int> peIdx;    // pe -> idx in msg->peElems
    if (!entry->isGrpSec()) peIdx.reserve(numpes);
    std::vector<int> mySubTreePEs;
    mySubTreePEs.reserve(numpes);
    // The first PE in my subtree should be me, the tree root (as required by the spanning tree builder)
    mySubTreePEs.push_back(CkMyPe());

    for (int i1=0; i1 < numpes; i1++) { // nIdx is now number of PEs
      if (entry->isGrpSec()) {
        // group sections
        if (msg->peElems[i1] != CkMyPe())
          mySubTreePEs.push_back(msg->peElems[i1]);
        else
          entry->setLocalGrpElem();
      } else {
        // array sections
        int i2 = i1*2;
        int pe = msg->peElems[i2];
        peIdx[pe] = i2;
        if (pe != CkMyPe()) {
          mySubTreePEs.push_back(pe);
        } else {
          int begin = msg->peElems[i2+1];
          int end = msg->peElems[i2+3];
          entry->localElem.reserve(entry->localElem.size() + (end - begin));
          for (int j=begin; j < end; j++)
            entry->localElem.push_back(msg->arrIdx[j]);
        }
      }
    }

    // The number of multicast children can be limited by the spanning tree factor 
    int num = mySubTreePEs.size() - 1, numchild = 0;
    if (factor <= 0) numchild = num;
    else numchild = num<factor?num:factor;
  
    entry->numChild = numchild;

    // If there are any children, go about building a spanning tree
    if (numchild) 
    {
        // Build the next generation of the spanning tree rooted at my PE
        bool isRoot = (msg->parent.get_pe() == CkMyPe());
        ST_RecursivePartition<TreeIterator> treeBuilder(false,!isRoot);
        numchild = treeBuilder.buildSpanningTree(mySubTreePEs.begin(), mySubTreePEs.end(), numchild);
        entry->numChild = numchild;

        CProxy_CkMulticastMgr  mCastGrp(thisgroup);

        // Ask each direct child to setup its subtree
        for (int i=0; i < numchild; i++)
        {
            TreeIterator subtreeStart = treeBuilder.begin(i), subtreeEnd = treeBuilder.end(i);

            // Find the total number of section member elements on this subtree
            int numSubTreeElems = 0;
            int numSubTreePes = treeBuilder.subtreeSize(i);
            multicastSetupMsg *m;

            if (entry->isGrpSec()) {
              m = new (0, numSubTreePes, 0) multicastSetupMsg;
            } else {
              for (TreeIterator j=subtreeStart; j != subtreeEnd; j++) {
                  int idx = peIdx[*j];
                  numSubTreeElems += (msg->peElems[idx+3] - msg->peElems[idx+1]);
              }
              m = new (numSubTreeElems, (numSubTreePes+1)*2, 0) multicastSetupMsg;
            }

            // Prepare the setup msg intended for the child
            m->parent = entryCookie(entry);
            m->nIdx = numSubTreePes;
            m->rootSid = msg->rootSid;
            m->redNo = msg->redNo;
            m->bfactor = msg->bfactor;
            m->forOldCookies = msg->forOldCookies;

            // Give each child the number, indices and location of its children
            int cntElems = 0, i2 = 0;
            for (TreeIterator j=subtreeStart; j != subtreeEnd; j++)
            {
                int childPE = *j;
                m->peElems[i2++] = childPE;
                if (!entry->isGrpSec()) {
                  m->peElems[i2++] = cntElems;
                  int i1 = peIdx[childPE];  // get index to pe in parent message
                  for (int k=msg->peElems[i1+1]; k < msg->peElems[i1+3]; k++) {
                    m->arrIdx[cntElems++] = msg->arrIdx[k];
                  }
                }
            }
            if (!entry->isGrpSec()) {
              m->peElems[i2++] = -1;
              m->peElems[i2] = cntElems;
            }

            int childroot = *subtreeStart;
            DEBUGF(("[%d] call set up %d numelem:%d, bfactor: %d\n", CkMyPe(), childroot, numSubTreeElems, m->bfactor));
            // Send the message to the child
            mCastGrp[childroot].setup(m);
        }
    }
    // else, tell yourself that your children are ready
    else 
        childrenReady(entry);
    delete msg;
}




void CkMulticastMgr::childrenReady(mCastEntry *entry)
{
    CProxy_CkMulticastMgr  mCastGrp(thisgroup);
    // Only a ready entry is replaced (rebuild) or torn down (a registered child).
    CkAssert(!entry->isObsolete());
    entry->setReady();

    DEBUGF(("[%d] childrenReady entry %p groupsection?: %d,  Arrayelems: %zu, GroupElems: %zu, redNo: %d\n", CkMyPe(), entry, entry->isGrpSec(), entry->allElem.size(), entry->allGrpElem.size(), entry->red.redNo));

    if (entry->hasParent()) 
        mCastGrp[entry->parentGrp.get_pe()].recvCookie(entry->parentGrp, entryCookie(entry));
    else if (rescaleTrees > 0) {
        rescaleTrees--;
        _ckRescaleHomeNotice(-1);
    }
#if SPLIT_MULTICAST
    // clear packet buffer
    while (!entry->packetBuf.isEmpty()) 
    {
        mCastPacket *packet = entry->packetBuf.deq();
        packet->cookie.get_val() = entry;
        mCastGrp[CkMyPe()].recvPacket(packet->cookie, packet->offset, packet->n, packet->data.data(), packet->seqno, packet->count, packet->totalsize, 1);
        delete packet;
    }
#endif
    // clear msg buffer
    while (!entry->msgBuf.isEmpty()) 
    {
        multicastGrpMsg *newmsg = entry->msgBuf.deq();
        DEBUGF(("[%d] release buffer %p ep:%d, msg-used?: %d\n", CkMyPe(), newmsg, newmsg->ep, UsrToEnv(newmsg)->isUsed()));
        newmsg->_cookie.get_val() = entry;
        mCastGrp[CkMyPe()].recvMsg(newmsg);
    }
    // release reduction msgs
    releaseFutureReduceMsgs(entry);
}




void CkMulticastMgr::recvCookie(CkSectionInfo sid, CkSectionInfo child)
{
  mCastEntry *entry = (mCastEntry *)sid.get_val();
  entry->children.push_back(child);
  entry->sentToChild.push_back(0);
  if (entry->children.size() == entry->numChild) {
    childrenReady(entry);
  }
}




/// On the section's home PE: the next multicast to the section rebuilds its
/// tree. Nothing to do while the tree is being built, or for a group section.
void CkMulticastMgr::rebuild(CkSectionInfo &sectId)
{
  mCastEntry *root = localRecord(sectId, "rebuild")->cur;
  if (!root->notReady()) root->needRebuild = 2;
}

/// Replace the root entry of rec, whose tree is built, by a new one, tear the
/// old tree down and build a new one. Returns the new root.
mCastEntry *CkMulticastMgr::rebuild(mCastRoot *rec)
{
  // tear down old tree
  mCastEntry *curCookie = rec->cur;
  CkAssert(!curCookie->newc && !curCookie->isObsolete() && !curCookie->notReady());

  //CmiPrintf("tree rebuild\n");
  mCastEntry *newCookie = keepEntry(new mCastEntry(curCookie));  // allocate table for this section

  // build a chain
  newCookie->oldc = curCookie;
  curCookie->newc = newCookie;

  rec->cur = newCookie;

  DEBUGF(("rebuild: redNo:%d oldc:%p newc;%p\n", newCookie->red.redNo, curCookie, newCookie));

  curCookie->setObsolete();

  resetCookie(newCookie);
  return newCookie;
}

void CkMulticastMgr::resetCookie(mCastEntry *newCookie)
{
  mCastEntry *oldCookie = newCookie->oldc;

  // get rid of old one: a direct call, so it is torn down before any freeup
  // for it can be sent
  DEBUGF(("reset: oldc: %p\n", oldCookie));
  obsoleteTree(oldCookie);

  // build a new one
  initCookie(newCookie);
}

/// Send m to each member of root's array section individually, without the tree
void CkMulticastMgr::SimpleSend(mCastEntry *root, multicastGrpMsg *m)
{
  CkArrayID a = root->getAid();
  const int ep = m->ep;
  DEBUGF(("[%d] SimpleSend: nElems: %zu\n", CkMyPe(), root->allElem.size()));
    // set an invalid cookie since we don't have it
  m->_cookie = CkSectionInfo(-1, NULL, 0, a);
  // Every element gets a copy except the last one, which gets m; m is freed
  // when the section has no element.
  const int n = (int)root->allElem.size();
  if (n == 0) {
     CkFreeMsg(m);
     return;
  }
  for (int i=0; i<n; i++) {
     CProxyElement_ArrayBase ap(a, root->allElem[i]);
     void *newMsg = (i == n-1) ? (void *)m : CkCopyMsg((void **)&m);
     ap.ckSend((CkArrayMessage *)newMsg,ep,CK_MSG_LB_NOTRACE);
  }
}

void CkMulticastMgr::ArraySectionSend(CkDelegateData *pd,int ep,void *m, int nsid, CkSectionID *sid, int opts)
{
        DEBUGF(("ArraySectionSend\n"));

    for (int snum = 0; snum < nsid; snum++) {
        void *msgCopy = m;
        if (nsid - snum > 1)
            msgCopy = CkCopyMsg(&m);
        sendToSection(pd, ep, msgCopy, &(sid[snum]), opts);
    }
}


void CkMulticastMgr::GroupSectionSend(CkDelegateData *pd,int ep,void *m, int nsid, CkSectionID *sid)
{

  DEBUGF(("[%d] GroupSectionSend, nsid: %d \n", CkMyPe(), nsid));
  for (int snum = 0; snum < nsid; snum++) {
    void *msgCopy = m;
    if (nsid - snum > 1)
      msgCopy = CkCopyMsg(&m);
    DEBUGF(("GroupSectionSend, msg-used(m):%d, msg-used(msgCopy):%d\n", UsrToEnv(m)->isUsed(), UsrToEnv(msgCopy)->isUsed()));
    sendToSection(pd, ep, msgCopy, &(sid[snum]), 0);
  }
}

void CkMulticastMgr::sendToSection(CkDelegateData *pd,int ep,void *m, CkSectionID *sid, int opts)
{
  multicastGrpMsg *msg = (multicastGrpMsg *)m;
  msg->ep = ep;
  CkSectionInfo &s = sid->_cookie;

#if CMK_LBDB_ON
  // Recorded on the sending PE, home or not. A group section has no _elems; off
  // the home PE the array may not have been created yet.
  if (LBManagerObj()->CollectingCommStats() && !sid->_elems.empty() && CkLocalBranch(s.get_aid())) {
    // fixme: running obj?
    CkLocMgr *mgr = CProxy_ArrayBase(s.get_aid()).ckLocMgr();
    // The members' ids as far as this process knows them now.
    ObjKeyList keys;
    keys.reserve(sid->_elems.size());
    CmiUInt8 key;
    for (const CkArrayIndex &idx : sid->_elems) {
      if (mgr->lookupID(idx, key)) keys.push_back(mgr->lbObjID(key));
    }
    LBManagerObj()->MulticastSend(mgr->getOMHandle(),keys.data(),keys.size(),UsrToEnv(msg)->getTotalsize());
  }
#endif

  mCastRoot *rec = homeRecord(s, "multicast");
  if (rec == NULL) {
    // The section's home is another PE: the whole message goes there. In
    // transit its cookie holds the section's name (val, and home in epoch),
    // this PE and this PE's sequence number for the home PE. seqTo is this
    // PE's: a branch runs on its own PE.
    const int home = homePe(s);
    CkAssert(this == CProxy_CkMulticastMgr(thisgroup).ckLocalBranch());
    msg->_cookie = CkSectionInfo(CkMyPe(), s.get_val(), (int)seqTo[home]++, s.get_aid());
    msg->_cookie.epoch = s.get_pe();
    CProxy_CkMulticastMgr(thisgroup)[home].recvFromRemote(msg);
    return;
  }
  sendFromHome(rec, msg);
}

/// A multicast sent through a section proxy on a PE other than the section's home
void CkMulticastMgr::recvFromRemote(multicastGrpMsg *msg)
{
  inOrder(msg->_cookie.get_pe(), (unsigned int)msg->_cookie.get_redNo(), [this, msg] {
    sendFromHome(findRecord(msg->_cookie.epoch, msg->_cookie.get_val(), "multicast"), msg);
  });
}

/// On a home PE: run op when seq is the next number from srcPe; one that
/// arrives early waits. What one PE forwards here (multicasts and reduction
/// clients, of any section) is handled in the order that PE issued it; there
/// is no order between PEs (doc/internals/section-trees.md, "Order").
void CkMulticastMgr::inOrder(int srcPe, unsigned int seq, std::function<void()> op)
{
  if (seq != seqFrom[srcPe]) {
    CkAssert((int)(seq - seqFrom[srcPe]) > 0);   // not a number already handled
    early.emplace(std::make_pair(srcPe, seq), std::move(op));
    return;
  }
  for (;;) {
    // Advanced before op runs: op may run user code (an inline delivery).
    unsigned int next = ++seqFrom[srcPe];
    op();
    auto it = early.find(std::make_pair(srcPe, next));
    if (it == early.end() || seqFrom[srcPe] != next) return;
    op = std::move(it->second);
    early.erase(it);
  }
}

/// Every multicast to the section of rec, on its home PE: rebuild the tree
/// if members have moved, then send msg down the tree from the root.
void CkMulticastMgr::sendFromHome(mCastRoot *rec, multicastGrpMsg *msg)
{
  mCastEntry *entry = rec->cur;
  // Group members do not move, so only an array section's tree is rebuilt.
  if (!entry->isGrpSec()) {
    // The first time we need to rebuild the spanning tree, we do p2p sends to refresh lastKnown
    if (entry->needRebuild == 1) {
      SimpleSend(entry, msg);
      entry->needRebuild = 2;
      return;
    }
    // else the second time, we just rebuild cos now we'll have all the lastKnown PEs
    if (entry->needRebuild == 2) entry = rebuild(rec);
  }
  sendFromRoot(entry, msg);
}

/// Count a multicast in injected at root, a root entry on this PE, and hand
/// it to root: whole, or as packets when it is at least split_threshold bytes.
void CkMulticastMgr::sendFromRoot(mCastEntry *root, multicastGrpMsg *msg)
{
  msg->_cookie = entryCookie(root);
  root->injected++;
#if SPLIT_MULTICAST
  CkSectionInfo s = msg->_cookie;   // a copy: packing may move the message
  // split multicast msg into SPLIT_NUM copies
  envelope *env = UsrToEnv(msg);
  CkPackMessage(&env);
  int totalsize = env->getTotalsize();
  int packetSize = 0;
  int totalcount = 0;
  if(totalsize < split_threshold){
    packetSize = totalsize;
    totalcount = 1;
  }else{
    packetSize = split_size;
    totalcount = totalsize/split_size;
    if(totalsize%split_size) totalcount++; 
    //packetSize = totalsize/SPLIT_NUM;
    //if (totalsize%SPLIT_NUM) packetSize ++;
    //totalcount = SPLIT_NUM;
  }
  CProxy_CkMulticastMgr  mCastGrp(thisgroup);
  int sizesofar = 0;
  char *data = (char*) env;
  if (totalcount == 1) {
    // the root of this section's tree is on this PE: just propagate msg
    CkUnpackMessage(&env);
    msg = (multicastGrpMsg *)EnvToUsr(env);
    recvMsg(msg);
    return;
  }
  for (int i=0; i<totalcount; i++) {
    int mysize = packetSize;
    if (mysize + sizesofar > totalsize) {
      mysize = totalsize-sizesofar;
    }
    //CmiPrintf("[%d] send to %d : mysize: %d total: %d \n", CkMyPe(), s.get_pe(), mysize, totalsize);
    mCastGrp[CkMyPe()].recvPacket(s, sizesofar, mysize, data, i, totalcount, totalsize, 0);
    sizesofar += mysize;
    data += mysize;
  }
  CmiFree(env);
#else
  DEBUGF((CkPrintf("sendToSection, msg-used :%d\n", UsrToEnv(msg)->isUsed()));
  recvMsg(msg);
#endif
}

void CkMulticastMgr::recvPacket(CkSectionInfo &&_cookie, int offset, int n, char *data, int seqno, int count, int totalsize, bool fromBuffer)
{
  int i;
  mCastEntry *entry = (mCastEntry *)_cookie.get_val();


  if (!fromBuffer && (entry->notReady() || !entry->packetBuf.isEmpty())) {
    entry->packetBuf.enq(new mCastPacket(_cookie, offset, n, data, seqno, count, totalsize));
//CmiPrintf("[%d] Buffered recvPacket: seqno: %d %d frombuf:%d empty:%d entry:%p\n", CkMyPe(), seqno, count, fromBuffer, entry->packetBuf.isEmpty(),entry);
    return;
  }

//CmiPrintf("[%d] recvPacket ready: seqno: %d %d buffer: %d entry:%p\n", CkMyPe(), seqno, count, fromBuffer, entry);

  // send to spanning tree children
  // can not optimize using list send because the difference in cookie
  CProxy_CkMulticastMgr  mCastGrp(thisgroup);
  for (i=0; i<entry->children.size(); i++) {
    if (seqno == 0) entry->sentToChild[i]++;
    mCastGrp[entry->children[i].get_pe()].recvPacket(entry->children[i], offset, n, data, seqno, count, totalsize, 0);
  }

  if (entry->asm_msg == NULL) {
    CmiAssert(entry->asm_fill == 0);
    entry->asm_msg = (char *)CmiAlloc(totalsize);
  }
  memcpy(entry->asm_msg+offset, data, n);
  entry->asm_fill += n;
  if (entry->asm_fill == totalsize) {
    // Reset the assembly before sendToLocal: delivering this message may
    // complete an old entry's count and free the entry (tryFree).
    char *asm_msg = entry->asm_msg;
    entry->asm_msg = NULL;
    entry->asm_fill = 0;
    CkUnpackMessage((envelope **)&asm_msg);
    multicastGrpMsg *msg = (multicastGrpMsg *)EnvToUsr((envelope*)asm_msg);
    msg->_cookie = _cookie;
//    mCastGrp[CkMyPe()].recvMsg(msg);
    sendToLocal(msg);
  }
//  if (fromBuffer) delete [] data;
}

void CkMulticastMgr::recvMsg(multicastGrpMsg *msg)
{
  int i;
  CkSectionInfo &sectionInfo = msg->_cookie;
  mCastEntry *entry = (mCastEntry *)msg->_cookie.get_val();
  CmiAssert((CkGroupID)entry->getAid() == sectionInfo.get_aid());

  if (entry->notReady()) {
    DEBUGF(("entry not ready, enq buffer %p, msg-used?: %d\n", msg, UsrToEnv(msg)->isUsed()));
    entry->msgBuf.enq(msg);
    return;
  }

  // send to spanning tree children
  // can not optimize using list send because the difference in cookie
  CProxy_CkMulticastMgr  mCastGrp(thisgroup);
  for (i=0; i<entry->children.size(); i++) {
    multicastGrpMsg *newmsg = (multicastGrpMsg *)CkCopyMsg((void **)&msg);
    newmsg->_cookie = entry->children[i];
    entry->sentToChild[i]++;
    mCastGrp[entry->children[i].get_pe()].recvMsg(newmsg);
  }

  sendToLocal(msg);
}

void CkMulticastMgr::sendToLocal(multicastGrpMsg *msg)
{
  int i;
  CkSectionInfo &sectionInfo = msg->_cookie;
  mCastEntry *entry = (mCastEntry *)msg->_cookie.get_val();
  CmiAssert((CkGroupID)entry->getAid() == sectionInfo.get_aid());
  CkGroupID aid = sectionInfo.get_aid();
  
  // send to local
  int nLocal;

  // if group section
  if(entry->isGrpSec()){
    nLocal = entry->localGrpElem;
    if(nLocal){
      DEBUGF(("[%d] send to local branch, GroupSection\n", CkMyPe()));
      CkAssert(nLocal == 1);
      if (_entryTable[msg->ep]->noKeep)
        CkSendMsgBranchInline(msg->ep, msg, CkMyPe(), aid, 0);
      else
        CkSendMsgBranch(msg->ep, msg, CkMyPe(), aid,0);
    }
    delivered(entry);
    return;
  }

  // else if array section
  nLocal = entry->localElem.size();
  DEBUGF(("[%d] send to local %d elems, ArraySection\n", CkMyPe(), nLocal));
  for (i=0; i<nLocal-1; i++) {
    CProxyElement_ArrayBase ap(aid, entry->localElem[i]);
    multicastGrpMsg *newm = (multicastGrpMsg *)CkCopyMsg((void **)&msg);
    ap.ckSend((CkArrayMessage *)newm, msg->ep, CK_MSG_LB_NOTRACE);
  }
  if (nLocal) {
    CProxyElement_ArrayBase ap(aid, entry->localElem[nLocal-1]);
    ap.ckSend((CkArrayMessage *)msg, msg->ep, CK_MSG_LB_NOTRACE);
  }
  else {
    CkAssert(!entry->hasParent());   // only a root, current or replaced, has no local members
    delete msg;
  }
  delivered(entry);
}

/// One counted message has arrived at entry; an old entry whose count is
/// complete is freed here (see tryFree).
void CkMulticastMgr::delivered(mCastEntry *entry)
{
  entry->received++;
  if (entry->freeRequested) tryFree(entry);
}



void CkGetSectionInfo(CkSectionInfo &id, void *msg)
{
  CkMcastBaseMsg *m = (CkMcastBaseMsg *)msg;
  if (!CkMcastBaseMsg::checkMagic(m)) {
    CmiPrintf("ERROR: This is not a CkMulticast message!\n");
    CmiAbort("Did you remember to do CkMulticast delegation, and inherit multicast message from CkMcastBaseMsg in correct order?");
  }
  // ignore invalid cookie sent by SimpleSend
  if (m->gpe() != -1) {
    id.get_pe() = m->gpe();
    id.get_val() = m->entry();
    id.get_aid() = m->_cookie.get_aid();
    id.epoch = m->_cookie.epoch;
    id.home = m->_cookie.home;
    id.name = m->_cookie.name;
  }
  // note: retain old redNo
}

// Reduction

void CkMulticastMgr::setReductionClient(CProxySection_ArrayBase &proxy, CkCallback *cb)
{
  std::vector<CkSectionInfo> secs;
  for (int i=0; i<proxy.ckGetNumSubSections(); i++)
    secs.push_back(proxy.ckGetSectionID(i)._cookie);
  setSectionClient(secs, cb);
}

//for group sections
void CkMulticastMgr::setReductionClient(CProxySection_Group &proxy, CkCallback *cb)
{
  std::vector<CkSectionInfo> secs;
  for (int i=0; i<proxy.ckGetNumSections(); i++)
    secs.push_back(proxy.ckGetSectionID(i)._cookie);
  setSectionClient(secs, cb);
}

/// Make a copy of *cb the client of the section with the sub-sections secs:
/// here if this PE is their home, else by a message to it. cb stays the
/// caller's. NULL means no client: a result goes to the callback of the
/// contributions.
void CkMulticastMgr::setSectionClient(const std::vector<CkSectionInfo> &secs, const CkCallback *cb)
{
  if (secs.empty()) return;
  checkCookie(secs[0], "setReductionClient");
  const int home = homePe(secs[0]);
  for (const CkSectionInfo &s : secs) {
    checkCookie(s, "setReductionClient");
    if (homePe(s) != home)
      CkAbort("CkMulticastMgr setReductionClient: the sub-sections of a cross-array section "
              "have different home PEs (%d and %d)", home, homePe(s));
  }
  if (home == CkMyPe()) {
    homeSectionClient(secs, cb);
    return;
  }
  // call1Fn runs its function on the PE that delivers the result, the home PE.
  if (cb != NULL && cb->type == CkCallback::call1Fn)
    CkAbort("CkMulticastMgr setReductionClient: called on PE %d for a section whose home is "
            "PE %d with a CkCallback(Ck1CallbackFn), whose function would run on PE %d; "
            "use CkCallback(fn, param), which runs on the PE that made it, or an "
            "entry-method CkCallback", CkMyPe(), home, home);
  CkAssert(this == CProxy_CkMulticastMgr(thisgroup).ckLocalBranch());
  CProxy_CkMulticastMgr(thisgroup)[home].recvSectionClient(secs, cb != NULL, cb ? *cb : CkCallback(),
                                                           CkMyPe(), seqTo[home]++);
}

/// entry: setReductionClient called off the home PE of secs, in srcPe's order
void CkMulticastMgr::recvSectionClient(const std::vector<CkSectionInfo> &secs, bool hasCb, const CkCallback &cb,
                                       int srcPe, unsigned int seq)
{
  inOrder(srcPe, seq, [this, secs, hasCb, cb] { homeSectionClient(secs, hasCb ? &cb : NULL); });
}

void CkMulticastMgr::homeSectionClient(const std::vector<CkSectionInfo> &secs, const CkCallback *cb)
{
  std::vector<mCastRoot *> recs;
  for (const CkSectionInfo &sec : secs) {
    recs.push_back(localRecord(sec, "setReductionClient"));
  }
  if (recs.size() > 1) {
    /** @warning: setReductionClient in cross section reduction should be phased out
     * Issue: https://github.com/charmplusplus/charm/issues/1249
     */
    // The section keeps the final reducer it got at delegation, so
    // sub-section results on their way are not lost; only the reducer's
    // client changes.
    CkAssert(recs[0]->xred != NULL);
    recs[0]->xred->setFinalCB(cb);
    // A sub-section that was given a client of its own takes the shared one again.
    for (mCastRoot *rec : recs) {
      sectionRedInfo &red = rec->cur->red;
      if (red.storedCallback != rec->xcb) {
        delete red.storedCallback;
        red.storedCallback = rec->xcb;
      }
    }
    return;
  }
  // One section. The shared callback of a cross-array section is not deleted.
  sectionRedInfo &red = recs[0]->cur->red;
  if (red.storedCallback != recs[0]->xcb) delete red.storedCallback;
  red.storedCallback = cb ? new CkCallback(*cb) : NULL;
}


void CkMulticastMgr::setReductionClient(CProxySection_ArrayElement &proxy, redClientFn fn,void *param)
{
  CkSectionInfo &id = proxy.ckGetSectionInfo();
  if (id.get_val() != NULL && homePe(id) != CkMyPe())
    CkAbort("CkMulticastMgr setReductionClient: a C-function client can be set only on the "
            "section's home PE %d, not on PE %d; use a CkCallback client when the section's "
            "owner migrates", homePe(id), CkMyPe());
  mCastEntry *entry = localRecord(id, "setReductionClient")->cur;
  entry->red.storedClient = fn;
  entry->red.storedClientParam = param;
}

inline CkReductionMsg *CkMulticastMgr::buildContributeMsg(int dataSize,void *data,CkReduction::reducerType type, CkSectionInfo &id, CkCallback &cb, int userFlag)
{
  CkReductionMsg *msg = CkReductionMsg::buildNew(dataSize, data);
  msg->reducer = type;
  msg->sid = id;
  msg->sourceFlag = -1;   // from array element
  msg->redNo = id.get_redNo();
  msg->gcount = 1;
  msg->rebuilt = (id.get_pe() == CkMyPe())?0:1;
  msg->callback = cb;
  msg->userFlag=userFlag;
  return msg;
}


void CkMulticastMgr::contribute(CkSectionInfo &id, int userFlag, int fragSize)
{
  CkCallback cb;
  contribute(0, NULL, CkReduction::nop, id, cb, userFlag, fragSize);
}

void CkMulticastMgr::contribute(CkSectionInfo &id, const CkCallback &cb, int userFlag, int fragSize)
{
  contribute(0, NULL, CkReduction::nop, id, cb, userFlag, fragSize);
}

void CkMulticastMgr::contribute(int dataSize,void *data,CkReduction::reducerType type, CkSectionInfo &id, int userFlag, int fragSize)
{
  CkCallback cb;
  contribute(dataSize, data, type, id, cb, userFlag, fragSize);
}


void CkMulticastMgr::contribute(int dataSize,void *data,CkReduction::reducerType type, CkSectionInfo &id, const CkCallback &cb, int userFlag, int fragSize)
{
  checkCookie(id, "contribute");
  if (!CkSectionRefreshCookie(id))
    CkAbort("CkMulticastMgr contribute: the cookie is from before a rescale that removed PEs, and "
            "PE %d has no member of its section [combo P49]. Keep a member's cookie in the member, "
            "pack it in its pup with the | operator, and contribute from its entry methods.", CkMyPe());

  int8_t nFrags;
  if (-1 == fragSize) {		// no frag
    nFrags = 1;
    fragSize = dataSize;
  }
  else {
    CmiAssert (dataSize >= fragSize);
    nFrags = dataSize/fragSize;
    if (dataSize%fragSize) nFrags++;
  }

  if (MAXFRAGS < nFrags) {
    CmiPrintf ("Recompile CkMulticast library for fragmenting msgs into more than %d fragments\n", MAXFRAGS);
    CmiAbort ("frag size too small\n");
  }

  // A copy of the proxy's cookie (home unset) names the section, not a tree entry
  int mpe = id.home < 0 ? homePe(id) : id.get_pe();
  CProxy_CkMulticastMgr  mCastGrp(thisgroup);

  // break the message into k-piece fragments
  int fSize = fragSize;
  for (int8_t i=0; i<nFrags; i++) {
    if ((0 != i) && ((nFrags-1) == i) && (0 != dataSize%fragSize)) {
      fSize = dataSize%fragSize;
    }

    CkReductionMsg *msg = CkReductionMsg::buildNew(fSize, data);

    // initialize the new msg
    msg->reducer            = type;
    msg->sid                = id;
    msg->nFrags             = nFrags;
    msg->fragNo             = i;
    msg->sourceFlag         = -1;
    msg->redNo              = id.get_redNo();
    msg->gcount             = 1;
    msg->rebuilt            = (mpe == CkMyPe())?0:1;
    msg->callback           = cb;
    msg->userFlag           = userFlag;


    CkpvAccess(_ckReductionCounts).sectionContributed++;
    mCastGrp[mpe].recvRedMsg(msg);

    data = (void*)(((char*)data) + fSize);
  }

  id.get_redNo()++;
  DEBUGF(("[%d] val: %d %p\n", CkMyPe(), id.get_pe(), id.get_val()));
}

CkReductionMsg* CkMulticastMgr::combineFrags (CkSectionInfo& id, 
                                              mCastEntry* entry,
                                              sectionRedInfo& redInfo) {
  int8_t i;
  int dataSize = 0;
  int8_t nFrags   = redInfo.msgs[0][0]->nFrags;

  // to avoid memcpy and allocation cost for non-pipelined reductions
  if (1 == nFrags) {
    CkReductionMsg* msg = redInfo.msgs[0][0];

    // free up the msg slot
    redInfo.msgs[0].clear();

    return msg;
  }

  for (i=0; i<nFrags; i++) {
    dataSize += redInfo.msgs[i][0]->dataSize;
  }

  CkReductionMsg *msg = CkReductionMsg::buildNew(dataSize, NULL);

  // initialize msg header
  msg->redNo      = redInfo.msgs[0][0]->redNo;
  msg->reducer    = redInfo.msgs[0][0]->reducer;
  msg->sid        = id;
  msg->nFrags     = nFrags;

  // I guess following fields need not be initialized
  msg->sourceFlag = 2;
  msg->rebuilt    = redInfo.msgs[0][0]->rebuilt;
  msg->callback   = redInfo.msgs[0][0]->callback;
  msg->userFlag   = redInfo.msgs[0][0]->userFlag;

  byte* data = (byte*)msg->getData ();
  for (i=0; i<nFrags; i++) {
    // copy data from fragments to msg
    memcpy(data, redInfo.msgs[i][0]->getData(), redInfo.msgs[i][0]->dataSize);
    data += redInfo.msgs[i][0]->dataSize;

    // free fragments
    delete redInfo.msgs[i][0];
    redInfo.msgs[i].clear();
  }

  return msg;
}



void CkMulticastMgr::reduceFragment (int index, CkSectionInfo& id,
                                     mCastEntry* entry, sectionRedInfo& redInfo,
                                     int currentTreeUp) {

    CProxy_CkMulticastMgr  mCastGrp(thisgroup);
    reductionMsgs& rmsgs = redInfo.msgs[index];
    int dataSize         = rmsgs[0]->dataSize;
    int i;
    int oldRedNo = redInfo.redNo;
    int nFrags   = rmsgs[0]->nFrags;
    int fragNo   = rmsgs[0]->fragNo;
    int userFlag = rmsgs[0]->userFlag;

    // Figure out (from one of the msg fragments) which reducer function to use
    CkReduction::checkSameReducer((int)rmsgs.size(), rmsgs.data());
    CkReduction::reducerType reducer = rmsgs[0]->reducer;
    CkReduction::reducerFn f= CkReduction::reducerTable()[reducer].fn;
    CkAssert(NULL != f);

    // Check if migration occurred in any of the subtrees, and pick one valid callback
    CkCallback msg_cb;
    int8_t rebuilt = 0;
    for (i=0; i<rmsgs.size(); i++) {
        if (rmsgs[i]->rebuilt) rebuilt = 1;
        if (!rmsgs[i]->callback.isInvalid()) msg_cb = rmsgs[i]->callback;
    }

    // Perform the actual reduction
    CkReductionMsg *newmsg = (*f)(rmsgs.size(), rmsgs.data());
    newmsg->redNo  = redInfo.redNo;
    newmsg->nFrags = nFrags;
    newmsg->fragNo = fragNo;
    newmsg->userFlag = userFlag;
    newmsg->reducer = reducer;

    // Increment the number of fragments processed
    redInfo.npProcessed ++;

    // Delete all the fragments which are no longer needed
    for (i=0; i<rmsgs.size(); i++)
        if (rmsgs[i]!=newmsg) delete rmsgs[i];
    rmsgs.clear();

    // If I am not the tree root
    if (entry->hasParent()) {
        // send up to parent
        newmsg->sid        = entry->parentGrp;
        newmsg->sourceFlag = 2;
        newmsg->redNo      = oldRedNo; ///< @todo: redundant, duplicate assignment?
        newmsg->gcount     = redInfo.gcount [index];
        newmsg->rebuilt    = rebuilt;
        newmsg->callback   = msg_cb;
        DEBUGF(("[%d] ckmulticast: send %p to parent %d\n", CkMyPe(), entry->parentGrp.get_val(), entry->parentGrp.get_pe()));
        mCastGrp[entry->parentGrp.get_pe()].recvRedMsg(newmsg);
    } else {
        // every contribution to this fragment has reached the root
        CkpvAccess(_ckReductionCounts).sectionReduced += redInfo.gcount [index];
        newmsg->sid = id;
        // A reducer that builds a new message leaves its callback unset; the
        // cross-array reducer (XArraySectionReducer) reads it from here
        newmsg->callback = msg_cb;
        // Buffer the reduced fragment
        rmsgs.push_back (newmsg);
        // If all the fragments have been reduced
        if (redInfo.npProcessed == nFrags) {
            // Combine the fragments
            newmsg = combineFrags (id, entry, redInfo);
            // Set the reference number based on the user flag at the contribute call
            CkSetRefNum(newmsg, userFlag);
            // Trigger the appropriate reduction client
            if (redInfo.storedCallback != NULL) {
                // A copy: a client run inline may set a new client, which
                // deletes the stored one.
                CkCallback client = *redInfo.storedCallback;
                client.send(newmsg);
            }
            else if ( !msg_cb.isInvalid() )
                msg_cb.send(newmsg);
            else if (redInfo.storedClient != NULL) {
                redInfo.storedClient(id, redInfo.storedClientParam, dataSize, newmsg->data);
                delete newmsg;
            }
            else
                CmiAbort("Did you forget to register a reduction client?");

            DEBUGF(("ckmulticast: redn client called - currentTreeUp: %d entry:%p oldc: %p\n", currentTreeUp, entry, entry->oldc));
            //
            if (currentTreeUp) {
                if (entry->oldc) {
                    // free old tree on same processor;
                    mCastGrp[CkMyPe()].freeup(CkSectionInfo(id.get_pe(), entry->oldc, 0, entry->getAid()), -1);
                    entry->oldc = NULL;
                }
            }
            // Indicate if a tree rebuild is required
            if (rebuilt && !entry->needRebuild) entry->needRebuild = 1;
        }
    }
}



/**
 * Called from:
 *   - contribute(): calls PE specified in the cookie
 *   - reduceFragment(): calls parent PE
 *   - recvRedMsg(): calls root PE (if tree is obsolete)
 *   - releaseFutureRedMsgs: calls this PE
 *   - releaseBufferedRedMsgs: calls root PE
 */
void CkMulticastMgr::recvRedMsg(CkReductionMsg *msg)
{
    int8_t i;
    /// Grab the section info embedded in the redn msg
    CkSectionInfo id = msg->sid;
    /// ... and get at the ptr which shows me which cookie to use
    mCastEntry *entry = (mCastEntry *)id.get_val();
    CmiAssert(entry!=NULL);
    if (id.home < 0) {
        // Made with a copy of the proxy cookie: a direct contribution to the
        // current root, counted in gcount only (doc/internals/section-trees.md)
        mCastRoot *rec = findRecord(id.get_pe(), id.get_val(), "contribute");
        entry = rec->cur;
        if (rec->xred != NULL)
            CkAbort("CkMulticastMgr contribute: copies of a cross-array or multi-group section "
                    "proxy's cookie are not supported, because ckGetSectionInfo() names only "
                    "the first sub-section [combo P66]; members of such sections take their "
                    "cookie with CkGetSectionInfo from a section multicast");
        if (msg->nFrags > 1)
            CkAbort("CkMulticastMgr contribute: a section contribution split into fragments "
                    "(fragSize) cannot use a copy of the section proxy's cookie [combo P65]; "
                    "use CkGetSectionInfo in an entry method that receives a section "
                    "multicast, or contribute without fragSize");
        if (msg->redNo < entry->red.redNo)
            CkAbort("CkMulticastMgr contribute: a copy of the section proxy's cookie counts %d "
                    "reductions, but the section has completed %d [combo P64]; a member takes "
                    "the copy before the section's first reduction", msg->redNo,
                    entry->red.redNo);
        if (!rec->warned) {
            rec->warned = true;
            CkPrintf("CkMulticast: section of %d members of %s %d (home PE %d) gets "
                     "contributions made with a copy of the section proxy's cookie, so every "
                     "member sends its contributions to the home PE; calling CkGetSectionInfo "
                     "in an entry method that receives a section multicast gives tree "
                     "reductions\n", entry->getNumAllElems(),
                     entry->isGrpSec() ? "group" : "array", ((CkGroupID)entry->getAid()).idx,
                     CkMyPe());
        }
        id = entryCookie(entry);
        msg->sid = id;
        msg->sourceFlag = 0;
        msg->rebuilt = 0;
    }
    checkEntry(entry, "contribute");

    CProxy_CkMulticastMgr  mCastGrp(thisgroup);

    //-------------------------------------------------------------------------
    /// If this cookie is obsolete
    if (entry->isObsolete()) {
        // Send up to root
        DEBUGF(("[%d] ckmulticast: section cookie obsolete. Will send to root %d\n", CkMyPe(), entry->rootSid.get_pe()));

        /// If I am the root, traverse the linked list of cookies to get the latest
        if (!entry->hasParent()) {
            mCastEntry *newentry = entry->newc;
            while (newentry && newentry->newc) newentry=newentry->newc;
            if (newentry) entry = newentry;
            CmiAssert(entry!=NULL);
        }

        ///
        if (!entry->hasParent() && !entry->isObsolete()) {
            /// Indicate it is not on old spanning tree
            msg->sourceFlag = 0;
        }
        /// If I am not the root or this latest cookie is also obsolete
        else {
            // Ensure that you're here with reason
            CmiAssert(entry->rootSid.get_pe() != CkMyPe() || entry->rootSid.get_val() != entry);
            // Edit the msg so that the recipient knows where to find its cookie
            msg->sid = entry->rootSid;
            msg->sourceFlag = 0;
            // Send the msg directly to the root of the redn tree
            mCastGrp[entry->rootSid.get_pe()].recvRedMsg(msg);
            return;
        }
    }

    /// Grab the locally stored redn info
    sectionRedInfo &redInfo = entry->red;


    DEBUGF(("[%d] RecvRedMsg, entry: %p, lcount: %d, cccount: %d, #localelems: %d, #children: %zu \n", CkMyPe(), (void *)entry, redInfo.lcount[msg->fragNo], redInfo.ccount[msg->fragNo], entry->getNumLocalElems(), entry->children.size()));

    //-------------------------------------------------------------------------
    /// If you've received a msg from a previous redn, something has gone horribly wrong somewhere!
    if (msg->redNo < redInfo.redNo) {
        CmiPrintf("[%d] msg redNo:%d, msg:%p, entry:%p redno:%d\n", CkMyPe(), msg->redNo, (void *)msg, (void *)entry, redInfo.redNo);
        CmiAbort("CkMulticast received a reduction msg with redNo less than the current redn number. Should never happen! \n");
    }

    //-------------------------------------------------------------------------
    /// If the current tree is not yet ready or if you've received a msg for a future redn, buffer the msg
    if (entry->notReady() || msg->redNo > redInfo.redNo) {
        DEBUGF(("[%d] Future redmsgs, buffered! msg:%p entry:%p ready:%d msg red:%d sys redno:%d\n", CkMyPe(), (void *)msg, (void *)entry, entry->notReady(), msg->redNo, redInfo.redNo));
        redInfo.futureMsgs.push_back(msg);
        return;
    }

    //-------------------------------------------------------------------------
    const int index = msg->fragNo;
    // New contribution from an ArrayElement
    if (msg->isFromUser()) {
        redInfo.lcount [index] ++;
    }
    // Redn from a child
    if (msg->sourceFlag == 2) {
        redInfo.ccount [index] ++;
    }
    // Total elems that have contributed the indexth fragment
    redInfo.gcount [index] += msg->gcount;

    //-------------------------------------------------------------------------
    // Buffer the msg
    redInfo.msgs [index].push_back(msg);

    //-------------------------------------------------------------------------
    /// Flag if this fragment can be reduced (if all local elements and children have contributed this fragment)
    int currentTreeUp = 0;
    if (redInfo.lcount [index] == entry->getNumLocalElems() && redInfo.ccount [index] == entry->children.size())
        currentTreeUp = 1;

    /// Flag (only at the redn root) if all array elements contributed all their fragments
    int mixTreeUp = 0;
    if (!entry->hasParent()) {
        mixTreeUp = 1;
        for (int8_t i=0; i<msg->nFrags; i++)
            if (entry->getNumAllElems() != redInfo.gcount [i])
                mixTreeUp = 0;
    }

    // If reduceFragment is not being called now, check if partialReduction is possible (streamable)
    if (!currentTreeUp && !mixTreeUp && redInfo.msgs[index].size() > 1 && CkReduction::reducerTable()[msg->reducer].streamable) {
      reductionMsgs& rmsgs = redInfo.msgs[index];
      CkReduction::checkSameReducer((int)rmsgs.size(), rmsgs.data());
      CkReduction::reducerType reducer = rmsgs[0]->reducer;
      CkReduction::reducerFn f= CkReduction::reducerTable()[msg->reducer].fn;
      CkAssert(f != NULL);

      int oldRedNo = redInfo.redNo;
      int nFrags   = rmsgs[0]->nFrags;
      int fragNo   = rmsgs[0]->fragNo;
      int userFlag = rmsgs[0]->userFlag;
      CkSectionInfo oldId = rmsgs[0]->sid;
      CkCallback msg_cb;
      int8_t rebuilt = 0;
      if (msg->rebuilt) rebuilt = 1;
      if (!msg->callback.isInvalid()) msg_cb = msg->callback;
      // Perform the actual reduction (streaming)
      CkReductionMsg *newmsg = (*f)(rmsgs.size(), rmsgs.data());
      newmsg->redNo  = oldRedNo;
      newmsg->nFrags = nFrags;
      newmsg->fragNo = fragNo;
      newmsg->userFlag = userFlag;
      newmsg->reducer = reducer;
      if (rebuilt) newmsg->rebuilt = 1;
      if (!msg_cb.isInvalid()) newmsg->callback = msg_cb;
      newmsg->gcount = redInfo.gcount[index];
      newmsg->sid = oldId;
      // Remove the current message that was pushed
      rmsgs.pop_back();
      delete msg;
      // Only the partially reduced message should be remaining in the msgs vector after partialReduction
      CkAssert(rmsgs.size() == 1);
    }

    //-------------------------------------------------------------------------
    /// If this fragment can be reduced, or if I am the root and have received all fragments from all elements
    if (currentTreeUp || mixTreeUp)
    {
        const int8_t nFrags = msg->nFrags;
        /// Reduce this fragment
        reduceFragment (index, id, entry, redInfo, currentTreeUp);
        if (!currentTreeUp) redInfo.mixed = 1;

        /// If all the fragments for the current reduction have been processed
        if (redInfo.npProcessed == nFrags) {

            /// Increment the reduction number in all of this section's cookies
            entry->incReduceNo();

            /// Reset bookkeeping counters
            for (i=0; i<nFrags; i++) {
                redInfo.lcount [i] = 0;
                redInfo.ccount [i] = 0;
                redInfo.gcount [i] = 0;
            }
            redInfo.npProcessed = 0;
            /// A child that did not carry every fragment still has the number
            /// this tree was built with (contributions were in flight in the
            /// old tree) and would hold the next reduction as a future one.
            if (redInfo.mixed) {
                redInfo.mixed = 0;
                sendRedNoToChildren(entry, redInfo.redNo);
            }
            /// Now that, the current redn is done, release any pending msgs from future redns
            releaseFutureReduceMsgs(entry);
        }
    }
}



void CkMulticastMgr::releaseFutureReduceMsgs(mCastEntryPtr entry)
{
  CProxy_CkMulticastMgr  mCastGrp(thisgroup);

  for (int i=0; i<entry->red.futureMsgs.size(); i++) {
    DEBUGF(("releaseFutureReduceMsgs: %p\n", entry->red.futureMsgs[i]));
    mCastGrp[CkMyPe()].recvRedMsg(entry->red.futureMsgs[i]);
  }
  entry->red.futureMsgs.clear();
}



// these messages have to be sent to root
void CkMulticastMgr::releaseBufferedReduceMsgs(mCastEntryPtr entry)
{
  int i;
  CProxy_CkMulticastMgr  mCastGrp(thisgroup);

  for (int j=0; j<MAXFRAGS; j++) {
    for (i=0; i<entry->red.msgs[j].size(); i++) {
      CkReductionMsg *msg = entry->red.msgs[j][i];
      DEBUGF(("releaseBufferedReduceMsgs:%p red:%d in entry:%p\n", msg, msg->redNo, entry));
      msg->sid = entry->rootSid;
      msg->sourceFlag = 0;
      mCastGrp[entry->rootSid.get_pe()].recvRedMsg(msg);
    }
    entry->red.msgs[j].clear();
  }


  for (i=0; i<entry->red.futureMsgs.size(); i++) {
    CkReductionMsg *msg = entry->red.futureMsgs[i];
    DEBUGF(("releaseBufferedFutureReduceMsgs: %p red:%d in entry: %p\n", msg,msg->redNo, entry));
    msg->sid = entry->rootSid;
    msg->sourceFlag = 0;
    mCastGrp[entry->rootSid.get_pe()].recvRedMsg(msg);
  }
  entry->red.futureMsgs.clear();
}



/// Send red to every child entry, counted (see obsoleteTree).
void CkMulticastMgr::sendRedNoToChildren(mCastEntry *entry, int red)
{
  CProxy_CkMulticastMgr mp(thisgroup);
  for (size_t i=0; i<entry->children.size(); i++) {
    mp[entry->children[i].get_pe()].updateRedNo((mCastEntry *)entry->children[i].get_val(), red);
    entry->sentToChild[i]++;
  }
}

void CkMulticastMgr::updateRedNo(mCastEntryPtr entry, int red)
{
  DEBUGF(("[%d] updateRedNo entry:%p to %d\n", CkMyPe(), entry, red));
  if (entry->red.redNo < red)
    entry->red.redNo = red;

  sendRedNoToChildren(entry, red);
  releaseFutureReduceMsgs(entry);
  // Sent only to a child, by its parent, which counted it; may free entry.
  delivered(entry);
}

// ------------------------- Rescale -------------------------

int _ckSectionEpoch = 0;

/// The present PEs, by the availability vector of the step that carries the
/// request, among which the sections of the PEs that leave are divided. Every
/// PE has the same vector.
static std::vector<int> heirs;

/// NULL if the program has destroyed the array
static CkArray *arrayOf(const mCastEntry *e) { return CProxy_ArrayBase(e->getAid()).ckLocalBranch(); }

static int heirOf(int pe) { return heirs[pe % heirs.size()]; }

/// The PE on which the client of a section homed here runs is one of those with
/// a nonzero stays, or it names no PE
static bool clientStays(const mCastRoot *rec, const std::vector<char> &stays)
{
  const sectionRedInfo &red = rec->cur->red;
  const CkCallback *cb = red.storedCallback;
  if (cb != NULL && cb == rec->xcb) cb = rec->xred->getFinalCB();
  if (red.storedClient != NULL || (cb != NULL && cb->type == CkCallback::call1Fn))
    return stays[CkMyPe()];
  const int pe = cb != NULL ? cb->rescalePe() : -1;
  return pe < 0 || stays[pe];
}

/// The sections homed here that a rescale after which only the PEs with a
/// nonzero stays do cannot carry over
int CkMulticastMgr::sectionsRefusingRemoval(const std::vector<char> &stays) const
{
  int n = 0;
  for (const mCastRoot *rec : homes)
    n += rec->cur->isGrpSec() || (arrayOf(rec->cur) != NULL && !clientStays(rec, stays));
  return n;
}

static void pupClient(PUP::er &p, CkCallback *&cb)
{
  bool client = cb != NULL;
  p | client;
  if (!client) return;
  if (p.isUnpacking()) cb = new CkCallback;
  p | *cb;
}

/// What a section's next home needs of the record of one array; r is NULL when
/// unpacking, which makes the record. shared is set if its results go to the
/// final reducer of a cross-array section, whose callback is not packed.
static mCastRoot *pupRecord(PUP::er &p, mCastRoot *r, bool &shared)
{
  int home = 0;
  CmiUInt8 name = 0;
  CkArrayID aid;
  if (r != NULL) {
    home = r->home;
    name = (CmiUInt8)r->name;
    aid = r->cur->getAid();
  }
  p | home;
  p | name;
  p | aid;
  if (r == NULL) {
    r = new mCastRoot(new mCastEntry(aid), home, (void *)name);
    r->cur->secHome = home;
    r->cur->secName = r->name;
    r->cur->setReady();
  }
  mCastEntry *e = r->cur;
  p | e->bfactor;
  p | e->allElem;
  p | e->red.redNo;
  p | shared;
  if (!shared) pupClient(p, e->red.storedCallback);
  return r;
}

/// The records of one section, one for each array; empty when unpacking
static void pupSection(PUP::er &p, std::vector<mCastRoot *> &recs)
{
  int n = recs.size();
  p | n;
  recs.resize(n, NULL);
  std::vector<CkCallback *> own(n, NULL);
  std::vector<char> shared(n, 0);
  for (int i = 0; i < n; i++) {
    bool s = recs[i] != NULL && recs[i]->xcb != NULL && recs[i]->cur->red.storedCallback == recs[i]->xcb;
    recs[i] = pupRecord(p, recs[i], s);
    shared[i] = s;
    own[i] = recs[i]->cur->red.storedCallback;
  }
  if (n == 1) return;
  CkCallback *final = p.isUnpacking() ? NULL : recs[0]->xred->getFinalCB();
  pupClient(p, final);
  if (!p.isUnpacking()) return;
  for (mCastRoot *rec : recs) rec->cur->red.storedCallback = NULL;
  makeXReducer(recs);
  for (int i = 0; i < n; i++)
    if (!shared[i]) recs[i]->cur->red.storedCallback = own[i];
  recs[0]->xred->setFinalCB(final);
  delete final;
}

std::vector<char> CkMulticastMgr::packRecords() const
{
  auto pupAll = [this](PUP::er &p) {
    for (size_t i = 0; i < homes.size();) {
      // The records of a cross-array section follow each other.
      std::vector<mCastRoot *> recs;
      do recs.push_back(homes[i++]);
      while (i < homes.size() && recs[0]->xred != NULL && homes[i]->xred == recs[0]->xred);
      if (!recs[0]->cur->isGrpSec()) pupSection(p, recs);
    }
  };
  PUP::sizer s;
  pupAll(s);
  std::vector<char> bytes(s.size());
  PUP::toMem p(bytes.data());
  pupAll(p);
  return bytes;
}

/// On a PE that may leave: sends its records to its heir, which answers with
/// arrived. Returns the number of answers to come.
int CkMulticastMgr::sendRecords(const CkCallback &arrived)
{
  sentRecords = packRecords();
  if (sentRecords.empty()) return 0;
  CProxy_CkMulticastMgr(thisgroup)[heirOf(CkMyPe())].recvRecords(CkMyPe(), sentRecords, arrived);
  return 1;
}

/// entry: kept until the next rescale that removes PEs. They replace the ones
/// srcPe sent here at an earlier step.
void CkMulticastMgr::recvRecords(int srcPe, const std::vector<char> &bytes, const CkCallback &arrived)
{
  records[srcPe] = bytes;
  arrived.send();
}

/// After a rescale that removed PEs: nothing is in flight. Every tree is
/// dropped; a section keeps its root entry, with its members, reduction
/// number and client. buildTrees builds the new trees.
void CkMulticastMgr::rescaleReset()
{
  seqTo.clear();
  seqFrom.clear();
  CkAssert(early.empty());
  // The records of the PEs that left, by the PEs' old numbers. A request that
  // was not carried out can have left some of which this PE is not the heir.
  for (auto &r : records) {
    if (CmiRescaleNewNode(r.first) >= 0 || heirOf(r.first) != _ckRescaleOldNode()) continue;
    PUP::fromMem p(r.second.data());
    while (p.size() < r.second.size()) {
      std::vector<mCastRoot *> recs;
      pupSection(p, recs);
      for (mCastRoot *rec : recs) {
        homes.push_back(rec);
        keepEntry(rec->cur);
        inherited[std::make_pair(rec->home, rec->name)] = rec;
      }
    }
  }
  records.clear();
  const ck::impl::XArraySectionReducer *last = NULL;
  for (mCastRoot *rec : homes) {
    mCastEntry *old = rec->cur;
    CkAssert(!old->notReady() && old->msgBuf.isEmpty() && old->red.futureMsgs.empty());
    rec->cur = new mCastEntry(old);
    CkCallback *cb = rec->cur->red.storedCallback;
    if (cb != NULL && cb != rec->xcb) cb->rescaleRenumber();
    if (rec->xred == NULL || rec->xred == last) continue;
    // Once for the sub-sections that share them
    last = rec->xred;
    *rec->xcb = CkCallback(ck::impl::processSectionContribution, rec->xred);
    if (rec->xred->getFinalCB() != NULL) rec->xred->getFinalCB()->rescaleRenumber();
  }
  for (mCastEntry *e : entries) delete e;
  entries.clear();
  for (mCastRoot *rec : homes) keepEntry(rec->cur);
}

/// The end of a rescale that removed PEs: ask the array's home of each member
/// of the sections homed here where the member is.
void CkMulticastMgr::buildTrees()
{
  located.clear();
  for (size_t s = 0; s < homes.size(); s++) {
    mCastEntry *e = homes[s]->cur;
    CkArray *array = arrayOf(e);
    if (array == NULL) e->allElem.clear();
    located.emplace_back(e->allElem.size());
    for (size_t i = 0; i < e->allElem.size(); i++)
      asked[array->homePe(e->allElem[i])].emplace_back(s, i);
  }
  rescaleTrees += homes.size();
  _ckRescaleHomeNotice(homes.size());
  for (const auto &a : asked) {
    // Runs of members of one array
    std::vector<int> ns;
    std::vector<CkGroupID> arrays;
    std::vector<CkArrayIndex> members;
    for (const auto &m : a.second) {
      mCastEntry *e = homes[m.first]->cur;
      if (arrays.empty() || !(arrays.back() == (CkGroupID)e->getAid())) {
        arrays.push_back(e->getAid());
        ns.push_back(0);
      }
      ns.back()++;
      members.push_back(e->allElem[m.second]);
    }
    CProxy_CkMulticastMgr(thisgroup)[a.first].locateMembers(CkMyPe(), ns, arrays, members);
  }
  if (asked.empty()) membersLocated(-1, {});  // sections with no member
}

/// entry: on the home of these array elements, which knows where they are
void CkMulticastMgr::locateMembers(int from, const std::vector<int> &ns, const std::vector<CkGroupID> &arrays,
                                   const std::vector<CkArrayIndex> &members)
{
  std::vector<int> pes;
  for (size_t k = 0; k < ns.size(); k++) {
    CkArray *array = CProxy_ArrayBase(arrays[k]).ckLocalBranch();
    for (int i = 0; i < ns[k]; i++) pes.push_back(array->lastKnown(members[pes.size()]));
  }
  CProxy_CkMulticastMgr(thisgroup)[from].membersLocated(CkMyPe(), pes);
}

/// entry: with the last answer, build the trees
void CkMulticastMgr::membersLocated(int from, const std::vector<int> &pes)
{
  auto it = asked.find(from);
  if (it != asked.end()) {
    for (size_t k = 0; k < pes.size(); k++) located[it->second[k].first][it->second[k].second] = pes[k];
    asked.erase(it);
  }
  if (!asked.empty()) return;
  for (size_t s = 0; s < homes.size(); s++) initCookie(homes[s]->cur, &located[s]);
  located.clear();
}

bool CkSectionRefreshCookie(CkSectionInfo &id)
{
  if (id.epoch == _ckSectionEpoch || id.home < 0) return true;
  auto it = treeEntries.find(std::make_pair(id.home, id.name));
  if (it == treeEntries.end()) return false;
  id.get_pe() = CkMyPe();
  id.get_val() = it->second;
  id.epoch = _ckSectionEpoch;
  return true;
}

template <typename F>
static void forEachManager(F f)
{
  for (const CkGroupID &gid : *CkpvAccess(_groupIDTable))
    if (auto *mgr = dynamic_cast<CkMulticastMgr *>(CkpvAccess(_groupTable)->find(gid).getObj())) f(mgr);
}

int CkSectionsRefusingRemoval(const std::vector<char> &stays)
{
  int n = CkDynSectionsMade();
  forEachManager([&](CkMulticastMgr *mgr) { n += mgr->sectionsRefusingRemoval(stays); });
  return n;
}

int CkSectionsChanged()
{
  int n = 0;
  forEachManager([&](CkMulticastMgr *mgr) { n += mgr->sectionsChanged(); });
  return n;
}

int CkSectionsSend(const std::vector<char> &avail, const CkCallback &arrived)
{
  heirs.clear();
  for (int pe = 0; pe < CkNumPes(); pe++)
    if (avail[pe]) heirs.push_back(pe);
  int n = 0;
  if (!avail[CkMyPe()]) forEachManager([&](CkMulticastMgr *mgr) { n += mgr->sendRecords(arrived); });
  return n;
}

void CkSectionRescaleReset(int oldPes)
{
  if (sectionHomes.empty())
    for (int pe = 0; pe < oldPes; pe++) sectionHomes.push_back(pe);
  if (CmiRescaleKeptNodes() < oldPes) {
    for (int &pe : sectionHomes) {
      const int now = CmiRescaleNewNode(pe);
      pe = now >= 0 ? now : CmiRescaleNewNode(heirOf(pe));
    }
    _ckSectionEpoch++;
    treeEntries.clear();
    forEachManager([](CkMulticastMgr *mgr) { mgr->rescaleReset(); });
  }
  // The PEs that joined, in the order in which PE 0 gives them their numbers of the run.
  for (int pe = CmiRescaleKeptNodes(); pe < CkNumPes(); pe++) sectionHomes.push_back(pe);
}

void CkSectionBuildTrees()
{
  forEachManager([](CkMulticastMgr *mgr) { mgr->buildTrees(); });
}

void CkPupSectionHomes(PUP::er &p)
{
  p | _ckSectionEpoch;
  p | sectionHomes;
}

#include "CkMulticast.def.h"

