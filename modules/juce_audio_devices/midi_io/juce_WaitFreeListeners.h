/*
  ==============================================================================

   This file is part of the JUCE framework.
   Copyright (c) Raw Material Software Limited

   JUCE is an open source framework subject to commercial or open source
   licensing.

   By downloading, installing, or using the JUCE framework, or combining the
   JUCE framework with any other source code, object code, content or any other
   copyrightable work, you agree to the terms of the JUCE End User Licence
   Agreement, and all incorporated terms including the JUCE Privacy Policy and
   the JUCE Website Terms of Service, as applicable, which will bind you. If you
   do not agree to the terms of these agreements, we will not license the JUCE
   framework to you, and you must discontinue the installation or download
   process and cease use of the JUCE framework.

   JUCE End User Licence Agreement: https://juce.com/legal/juce-8-licence/
   JUCE Privacy Policy: https://juce.com/juce-privacy-policy
   JUCE Website Terms of Service: https://juce.com/juce-website-terms-of-service/

   Or:

   You may also use this code under the terms of the AGPLv3:
   https://www.gnu.org/licenses/agpl-3.0.en.html

   THE JUCE FRAMEWORK IS PROVIDED "AS IS" WITHOUT ANY WARRANTY, AND ALL
   WARRANTIES, WHETHER EXPRESSED OR IMPLIED, INCLUDING WARRANTY OF
   MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE, ARE DISCLAIMED.

  ==============================================================================
*/

namespace juce
{

/*
    Similar to ListenerList, but more suitable for the (rare!) cases where
    updates are triggered from a real-time thread. Adding and removing
    listeners might block.

    PRECYNE PATCH: call() may run on several threads at once. The lists that all open MIDI
    ports share on Windows (allInputs, allOutputs) are called from every port's own thread.
    With the original "in use" bit, two ports delivering at the same moment could leave the bit
    set for good, and closing the port then waited in remove() for ever.

    @tags{Audio}
*/
template <typename Listener>
class WaitFreeListeners
{
public:
    WaitFreeListeners() = default;

    /** Registers a receiver, *not* wait-free */
    void add (Listener& r)
    {
        const std::scoped_lock lock { mainCopyMutex };
        mainCopy.emplace (&r, std::make_shared<Entry> (r));

        auto entries = std::make_shared<Entries>();
        entries->reserve (mainCopy.size());

        for (const auto& item : mainCopy)
            entries->push_back (item.second);

        std::shared_ptr<const Entries> published { std::move (entries) };

        // Only the pointer changes hands under the spin lock: the old list is released after it
        const SpinLock::ScopedLockType publishedLock { publishedMutex };
        std::swap (published, publishedEntries);
    }

    /** Removes a listener, *not* wait-free. The listener isn't being called any more when this returns,
        so it must not be used from inside the listener's own callback.
    */
    void remove (Listener& l)
    {
        const auto entry = std::invoke ([&]() -> std::shared_ptr<Entry>
        {
            const std::scoped_lock lock { mainCopyMutex };
            const auto iter = mainCopy.find (&l);
            return iter != mainCopy.end() ? iter->second : nullptr;
        });

        if (entry == nullptr)
            return;

        // No new callbacks start after this, so the wait always ends
        entry->state.fetch_or (removedFlag);

        while ((entry->state.load() & ~removedFlag) != 0)
            Thread::yield();

        const std::scoped_lock lock { mainCopyMutex };

        if (const auto iter = mainCopy.find (&l); iter != mainCopy.end() && iter->second == entry)
            mainCopy.erase (iter);
    }

    /** Notifies all registered receivers, may be called concurrently with add/remove and with itself.
        Waits only while another thread copies or swaps the pointer to the list.
    */
    template <typename Callback>
    void call (Callback&& callback) const
    {
        const auto entries = std::invoke ([&]
        {
            const SpinLock::ScopedLockType lock { publishedMutex };
            return publishedEntries;
        });

        if (entries == nullptr)
            return;

        for (const auto& entry : *entries)
        {
            if ((entry->state.fetch_add (1) & removedFlag) == 0)
                callback (*entry->listener);

            entry->state.fetch_sub (1);
        }
    }

    JUCE_DECLARE_NON_COPYABLE (WaitFreeListeners)
    JUCE_DECLARE_NON_MOVEABLE (WaitFreeListeners)

private:
    static constexpr uint32_t removedFlag = 0x80000000;

    struct Entry
    {
        explicit Entry (Listener& l) : listener (&l) {}

        Listener* listener;
        std::atomic<uint32_t> state { 0 };      // How many callbacks are running, and removedFlag
    };

    using Entries = std::vector<std::shared_ptr<Entry>>;

    std::map<Listener*, std::shared_ptr<Entry>> mainCopy;
    std::shared_ptr<const Entries> publishedEntries;

    mutable std::mutex mainCopyMutex;
    mutable SpinLock publishedMutex;
};
} // namespace juce
