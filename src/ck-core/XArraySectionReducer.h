#include "charm++.h"

#ifndef X_ARRAY_SECTION_REDUCER_H
#define X_ARRAY_SECTION_REDUCER_H

namespace ck {
    namespace impl {

/** Helper class to complete the last step in a cross-array reduction
 *
 * Simply buffers a bunch of reduction messages as they arrive via
 * subsection reductions and performs a final reduction on these to generate
 * the final reduced message which is passed on to the client.
 *
 * @note: Temporary entity meant to exist only until delegated cross-array
 * reductions are implemented more optimally.
 */
class XArraySectionReducer
{
    public:
        ///
        XArraySectionReducer(int _numSubSections)
            : numSubSections(_numSubSections), finalCB(nullptr)
        {
            CkAssert(numSubSections > 0);
        }

        /// The client of the final result: a copy of *cb, or with nullptr
        /// the callback of the contributions.
        void setFinalCB(const CkCallback *cb)
        {
            delete finalCB;
            finalCB = cb ? new CkCallback(*cb) : nullptr;
        }

        CkCallback *getFinalCB() const { return finalCB; }

        ///
        ~XArraySectionReducer()
        {
            delete finalCB;
        }

        /// Each subsection reduction message needs to be passed in here
        void acceptSectionContribution(CkReductionMsg *msg)
        {
            int redNo = msg->redNo;
            // Open, for the rescale point, until the last subsection's arrives
            CkpvAccess(_ckReductionCounts).sectionContributed++;
            msgMap[redNo].push_back(msg);
            // Check if partialReduction is possible (streamable) across subsections
            if (msgMap[redNo].size() > 1 && CkReduction::reducerTable()[msg->reducer].streamable) {
              CkReduction::checkSameReducer((int)msgMap[redNo].size(), msgMap[redNo].data());
              CkReduction::reducerFn f = CkReduction::reducerTable()[msg->reducer].fn;
              CkReductionMsg *intermediateReducedMsg = (*f)(msgMap[redNo].size(), msgMap[redNo].data());
              msgMap[redNo].pop_back();
              // Only the partially reduced message should be remaining in the msgs vector after partialReduction
              CkAssert(intermediateReducedMsg == msgMap[redNo][0]);
              // Copy the reducer and the user flag in the newly created message which will be used in the finalReducer()
              intermediateReducedMsg->reducer = msg->reducer;
              intermediateReducedMsg->userFlag = msg->userFlag;
              delete msg;
            }
            numReceivedMap[redNo]++;
            if (numReceivedMap[redNo] >= numSubSections)
              finalReducer(redNo);
        }

    private:
        /// Triggered after all subsections have completed their reductions for a particular redNo
        void finalReducer(int redNo)
        {
            CkpvAccess(_ckReductionCounts).sectionReduced += numSubSections;
            // Get a handle on the reduction function for this message
            CkReduction::checkSameReducer((int)msgMap[redNo].size(), msgMap[redNo].data());
            CkReductionMsg *first = msgMap[redNo][0];
            CkReduction::reducerType reducer = first->reducer;
            int userFlag = first->userFlag;
            CkCallback cb = first->callback;
            CkReduction::reducerFn f = CkReduction::reducerTable()[reducer].fn;
            // Perform an extra reduction step on all the subsection reduction msgs
            CkReductionMsg *finalMsg = (*f)(msgMap[redNo].size(), msgMap[redNo].data());
            // The reducer function resets these fields (buildNew); the client
            // sees them as in a single-section reduction
            finalMsg->reducer = reducer;
            finalMsg->userFlag = userFlag;
            CkSetRefNum(finalMsg, userFlag);
            // Send the final reduced msg to the client
            if (finalCB == nullptr)
                cb.send(finalMsg);
            else {
                // A copy: a client run inline may set the next client.
                CkCallback client = *finalCB;
                client.send(finalMsg);
            }
            // Delete the subsection redn msgs, accounting for any msg reuse
            auto& msgs = msgMap[redNo];
            for (auto *msg:msgs) {
              if (msg != finalMsg) delete msg;
            }
            // Reset the msg list and counters for the corresponding redNo
            msgMap.erase(redNo);
            numReceivedMap.erase(redNo);
        }

        // The number of subsection redn msgs to expect
        const int numSubSections;
        // The final client callback after all redn are done
        CkCallback *finalCB;
        // A map of counters indexed using redNo to track when all the subsection redns are complete
        // Since a single instance of this class is used to stitch the reductions across arrays,
        // multiple callbacks to a particular cross section array are tagged using their redNo
        std::map<int, int> numReceivedMap;
        // A map storing a list of subsection redn msgs indexed using redNo
        std::map<int, std::vector<CkReductionMsg *> > msgMap;
};


typedef XArraySectionReducer XGroupSectionReducer;


/// The reduction client that has to be registered for each subsection
void processSectionContribution (void *that, void *msg)
{
    CkAssert(that);
    reinterpret_cast<XArraySectionReducer*>(that)->acceptSectionContribution(reinterpret_cast<CkReductionMsg*>(msg));
}

    } // end namespace impl
} // end namespace ck

#endif // X_ARRAY_SECTION_REDUCER_H

