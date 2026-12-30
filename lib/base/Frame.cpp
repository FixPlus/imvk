#include "imvk/base/Object.hpp"

namespace imvk {

SubmissionID Frame::submit(vkw::SubmitInfo info) const {
  return engine().submit(*this, std::move(info));
}
bool Frame::wait(SubmissionID submission, uint64_t timeoutNs) const {
  return engine().wait(*this, submission, timeoutNs);
}
bool Frame::isComplete(SubmissionID submission) const {
  return engine().isComplete(*this, submission);
}
void Frame::waitSubmitted() const { engine().waitSubmitted(*this); }

void intrusive_ptr_add_ref(FONodeBase *p) { p->m_refCount++; }
void intrusive_ptr_release(FONodeBase *p) {
  if (--(p->m_refCount) == 0)
    delete p;
}

} // namespace imvk