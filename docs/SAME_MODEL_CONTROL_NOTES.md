# Same-model control: note written before the Flickr runs

The refit check reproduced the saved validation accuracy exactly on Cora and CiteSeer (one run each).
On Flickr it did not for every seed. Seven saved runs were refitted (3101-3107), validation only: four
matched exactly, and three differed by 0.05, 0.18, and 0.004 points. Repeated refits agree with each
other, and the code is the same commit for `src` and `configs`. The exact cause was not found. Flickr is
run anyway, with the saved scores kept for the searched edges, because the shifts are small. A Flickr
difference of about 0.2 points or less must not be interpreted.

Cora and CiteSeer were run and analysed before this note. No Flickr test score of this control existed.
