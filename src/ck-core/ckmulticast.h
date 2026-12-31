#ifndef _MULTICAST
#define _MULTICAST

#include "pup.h"
#include <functional>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
class mCastEntry;
struct mCastRoot;

class multicastSetupMsg;
class multicastGrpMsg;
class cookieMsg;
class CkMcastBaseMsg;
class sectionRedInfo;

typedef mCastEntry * mCastEntryPtr;
PUPbytes(mCastEntryPtr)

#define MAXMCASTCHILDREN 2

#include "CkMulticast.decl.h"

typedef void (*redClientFn)(CkSectionInfo sid, void *param,int dataSize,void *data);

/// Retrieve section info from a multicast msg. Part of API
extern void CkGetSectionInfo(CkSectionInfo &id, void *msg);

class CProxySection_ArrayElement;

/**
 * A multicast manager group that is a CkDelegateMgr. Can manage all sections of different 
 * chare arrays, so all functions need a CkSectionInfo parameter to tell CkMulticastMgr which 
 * array section it should work on.
 */
class CkMulticastMgr: public CkDelegateMgr 
{
    private:
        int dfactor;           // default spanning tree branch factor for this CkMulticastMgr, can be negative
        unsigned int split_size;
        unsigned int split_threshold;
        /// Order of what a PE forwards to a section's home PE: the next
        /// number this PE gives a home PE, the next one this PE, as a home,
        /// handles from a sender, and what arrived ahead of its turn. Not
        /// pupped, like the entries and records.
        std::unordered_map<int, unsigned int> seqTo, seqFrom;
        std::map<std::pair<int, unsigned int>, std::function<void()> > early;
        /// The records of the sections homed here, and every tree entry on this PE
        std::vector<mCastRoot *> homes;
        /// Those of homes that came from a PE that left, by the section's name
        std::map<std::pair<int, void *>, mCastRoot *> inherited;
        /// Packed records from PEs that may leave (recvRecords)
        std::map<int, std::vector<char> > records;
        std::vector<char> sentRecords;  // what sendRecords last sent
        std::vector<char> packRecords() const;
        std::unordered_set<mCastEntry *> entries;
        /// Between CkSectionBuildTrees and its last answer: for each PE asked,
        /// the members asked for (index in homes, index in allElem), in order
        std::map<int, std::vector<std::pair<int, int> > > asked;
        /// The PEs of the members of each section of homes
        std::vector<std::vector<int> > located;
        mCastEntry *keepEntry(mCastEntry *e) { entries.insert(e); return e; }
        void setProxyCookie(CkSectionInfo &c, mCastEntry *entry);
        mCastRoot *findRecord(int home, void *name, const char *what);
        mCastRoot *homeRecord(const CkSectionInfo &s, const char *what);
        mCastRoot *localRecord(const CkSectionInfo &s, const char *what);
        void inOrder(int srcPe, unsigned int seq, std::function<void()> op);

    public:
        // ------------------------- Cons/Des-tructors ------------------------
        CkMulticastMgr(CkMigrateMessage *m)  {}
        CkMulticastMgr(int _dfactor = 2, unsigned int _split_size = 8192, unsigned int _split_threshold = 8192):
            dfactor(_dfactor),
            split_size(_split_size),
            split_threshold(_split_threshold) {}
        bool useDefCtor(void){ return true; }
        void pup(PUP::er &p){ 
		CkDelegateMgr::pup(p);
		p|dfactor;
		p|split_size;
		p|split_threshold;
	}

        // ------------------------- Rescale (doc/internals/section-trees.md) ------------------------
        int sectionsRefusingRemoval(const std::vector<char> &stays) const;
        bool sectionsChanged() const { return packRecords() != sentRecords; }
        int sendRecords(const CkCallback &arrived);
        /// entry
        void recvRecords(int srcPe, const std::vector<char> &bytes, const CkCallback &arrived);
        void rescaleReset();
        void buildTrees();
        /// entry
        void locateMembers(int from, const std::vector<int> &ns, const std::vector<CkGroupID> &arrays,
                           const std::vector<CkArrayIndex> &members);
        /// entry
        void membersLocated(int from, const std::vector<int> &pes);

        // ------------------------- Spanning Tree Setup ------------------------
        /// Stuff section member info into CkSectionInfo and call initCookie for the tree building
        void setSection(CkSectionInfo &id, CkArrayID aid, CkArrayIndex *, int n);
        /// Stuff section member info into CkSectionInfo and call initCookie for the tree building, with factor
        void setSection(CkSectionInfo &id, CkArrayID aid, CkArrayIndex *, int n, int factor);
        /// Not supported: aborts
        void setSection(CkSectionInfo &id);
        /// @deprecated { Use the other setSection methods }
        void setSection(CProxySection_ArrayElement &proxy);
        /// entry Start the build of a (branch of a) spanning tree rooted at you
        void setup(multicastSetupMsg *);
        /// entry My direct children in the tree use this to tell me that they are ready
        void recvCookie(CkSectionInfo sid, CkSectionInfo child);
        /// Notify my tree parent (if any) that I am are ready
        void childrenReady(mCastEntry *entry);
        // ------------------------- Spanning Tree Teardown ------------------------
        /// entry Marks tree as obsolete, releases buffered msgs and propagates the call to children
        void teardown(CkSectionInfo s);
        /// entry Frees the old spanning tree once every counted message has arrived. Propagates the call to children
        void freeup(CkSectionInfo s, int expected);
        void tryFree(mCastEntry *sect);
        void obsoleteTree(mCastEntry *sect);
        void sendRedNoToChildren(mCastEntry *entry, int red);
        void delivered(mCastEntry *entry);
        // ------------------------- Multicasts ------------------------
        /// entry
        void recvMsg(multicastGrpMsg *m);
        /// entry A multicast sent through a section proxy on a PE other than the section's home
        void recvFromRemote(multicastGrpMsg *m);
        void sendFromHome(mCastRoot *rec, multicastGrpMsg *m);
        void sendFromRoot(mCastEntry *root, multicastGrpMsg *m);
        /// entry
        void sendToLocal(multicastGrpMsg *m);
        /// entry
        void recvPacket(CkSectionInfo &&_cookie, int offset, int n, char *data, int seqno, int count, int totalsize, bool fromBuffer);
        // ------------------------- Reductions ------------------------
        /// entry Accept a redn msg from a child in the spanning tree
        void recvRedMsg(CkReductionMsg *msg);
        /// entry Update the current completed redn num to input value
        void updateRedNo(mCastEntryPtr, int red);
        /// Configure a client to accept the reduction result
        void setReductionClient(CProxySection_ArrayElement &, redClientFn fn,void *param=NULL);
        /// Configure a client to accept the reduction result. The manager
        /// copies *cb; the pointer stays the caller's. Valid on any PE.
        void setReductionClient(CProxySection_ArrayBase &, CkCallback *cb);
        /// Aborts, naming the call what, when cookie s is empty
        static void checkCookie(const CkSectionInfo &s, const char *what);
        /// reduction trigger
        void contribute(CkSectionInfo &sid, int userData=-1, int fragSize=-1);
        void contribute(CkSectionInfo &sid, const CkCallback& cb, int userData=-1, int fragSize=-1);
        void contribute(int dataSize,void *data,CkReduction::reducerType type, CkSectionInfo &sid, int userData=-1, int fragSize=-1);
        template <typename T>
        void contribute(std::vector<T> &data, CkReduction::reducerType type, CkSectionInfo &sid, int userData=-1, int fragSize=-1)
        { contribute(sizeof(T)*data.size(), data.data(), type, sid, userData, fragSize); }
        /// reduction trigger with a callback
        void contribute(int dataSize,void *data,CkReduction::reducerType type, CkSectionInfo &sid, const CkCallback &cb,
                        int userData=-1, int fragSize=-1);
        template <typename T>
        void contribute(std::vector<T> &data, CkReduction::reducerType type, CkSectionInfo &sid, const CkCallback &cb,
                        int userData=-1, int fragSize=-1)
        { contribute(sizeof(T)*data.size(), data.data(), type, sid, cb, userData, fragSize); }
        /// @note: User should be careful while passing non-default value of fragSize. fragSize%sizeof(data_type) should be zero


        /// Does nothing; kept for source compatibility
        void resetSection(CProxySection_ArrayBase &proxy);
        /// entry setReductionClient called off the section's home PE
        void recvSectionClient(const std::vector<CkSectionInfo> &secs, bool hasCb, const CkCallback &cb,
                               int srcPe, unsigned int seq);
        /// Implement the CkDelegateMgr interface to accept the delegation of a section proxy
        virtual void initDelegateMgr(CProxy *proxy, int opts=0);
        /// To implement the CkDelegateMgr interface for section mcasts
        void ArraySectionSend(CkDelegateData *pd,int ep,void *m, int nsid, CkSectionID *s, int opts);
        /// Send individually to each section member. Used when tree is out-of-date and needs a rebuild
        void SimpleSend(mCastEntry *root, multicastGrpMsg *m);
        /// The next multicast rebuilds the spanning tree; on the section's home PE
        void rebuild(CkSectionInfo &);

        // ------------------------- Group Section Functions ------------------------
        /// As for an array section: *cb is copied
        void setReductionClient(CProxySection_Group &proxy, CkCallback *cb);
        /// release buffered contributed messages, send them to parent
        void GroupSectionSend(CkDelegateData *pd,int ep,void *m,int nsid,CkSectionID *s);

    private:
        /// Fill the SectionInfo cookie in the SectionID obj with relevant info
        void prepareCookie(mCastEntry *entry, CkSectionID &sid, const CkArrayIndex *al, int count, CkArrayID aid);
        mCastEntry *rebuild(mCastRoot *rec);
        void setSectionClient(const std::vector<CkSectionInfo> &secs, const CkCallback *cb);
        void homeSectionClient(const std::vector<CkSectionInfo> &secs, const CkCallback *cb);
        /// Call setup() to start the build of the spanning tree rooted at entry
        void initCookie(mCastEntry *entry, const std::vector<int> *pes = NULL);
        /// Actually trigger the multicast to a section of a chare array
        void sendToSection(CkDelegateData *pd,int ep,void *m, CkSectionID *sid, int opts);
        /// Mark old cookie spanning tree as old and build a new one
        void resetCookie(mCastEntry *newCookie);
        ///
        void releaseBufferedReduceMsgs(mCastEntryPtr entry);
        /// Release buffered redn msgs from later reductions which arrived early (out of order)
        void releaseFutureReduceMsgs(mCastEntryPtr entry);
        ///
        inline CkReductionMsg *buildContributeMsg(int dataSize,void *data,CkReduction::reducerType type, CkSectionInfo &id, CkCallback &cb, int userFlag=-1);
        /// Reduce one fragment of a reduction msg and handle appropriately (transmit up the tree, buffer, combine etc)
        void reduceFragment (int index, CkSectionInfo& id, mCastEntry* entry, sectionRedInfo& redInfo, int currentTreeUp);
        /// At the tree root: Combine all msg fragments for final delivery to the client
        CkReductionMsg* combineFrags (CkSectionInfo& id, mCastEntry* entry, sectionRedInfo& redInfo);

        // ------------------------- Group Section Functions ------------------------
        /// Implement the CkDelegateMgr interface to accept the delegation of a section proxy
        void initGrpDelegateMgr(CProxySection_Group *proxy, int opts);
        /// Fill the SectionInfo cookie in the SectionID obj with relevant info
        void prepareGrpCookie(mCastEntry *entry, CkSectionID &sid, const int *pelist, int count, CkGroupID gid);
        /// Call setup() to start the build of the spanning tree rooted at entry
        void initGrpCookie(mCastEntry *entry);
};

#endif
