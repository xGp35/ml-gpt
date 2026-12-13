from typing import List


class Solution:
    def get_merges(self, corpus: str, num_merges: int) -> List[List[str]]:
        # 1. Split corpus into a list of individual characters
        # 2. For each merge step:
        #    a. Count frequency of all adjacent token pairs
        #    b. Find the most frequent pair (break ties lexicographically)
        #    c. Merge all non-overlapping occurrences left to right
        #    d. Record the merge as [token_a, token_b]
        # 3. Return the list of merges performed
        tokens = list(corpus)

        def get_stats(ids):
            counts = {}
            for pair in zip(ids, ids[1:]): # nice way of iterating of consecutive words
                counts[pair] = counts.get(pair,0) + 1
            return counts
        
        #stats = get_stats(tokens)
        # sorted(((v,k) for k,v in stats.items()), reverse=True)
        #top_pair = max(stats, key=stats.get)

        # Karpathy's version - slight tweak in "== pair:" line
        def merge(ids, pair, idx):
            # in the list of ints (ids), replace all consecuive occurences of pair with the new token idx
            newids = []
            i=0
            while i < len(ids):
                # if we are not at the very last position AND the pair matches, replace it
                if i < len(ids) - 1 and (ids[i], ids[i+1]) == pair:
                    # this is necessary, otherwise we'd skip the last element if its not part of a pair
                    newids.append(idx)
                    i += 2
                else:
                    newids.append(ids[i])
                    i += 1
            return newids
        
        #tokens2 = merge(tokens, top_pair, 256)
        merges = []
        newtokens = list(tokens) # This is just a pythonic shortcut for creating copy.deepcopy()
        for i in range(num_merges): # Do we usually decide the number of merge steps? - Yes, Hyperparameter
            stats = get_stats(newtokens)
            top_pair = min(stats, key= lambda x: (-stats[x],x))
            newtokens = merge(newtokens, top_pair, "".join(top_pair))
            merges.append(list(top_pair))
        return merges
            

