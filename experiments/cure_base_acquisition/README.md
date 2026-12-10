# Complete challenge-free base acquisition

The local collection now contains **98 challenge-free base videos and98 matching annotation files**, 49 real and49 virtual sequences. Full decoding covers29,400 frames, with68 official training and30 official test source IDs. Video bytes total4,414,411,784 (~4.41GB). This is the challenge-free base, **not** the full5,733 corrupted variants or233.61GB archive.

All98 annotations parse against their300-frame videos.97 videos decode without warnings. Source `02_40` still emits H.264 warnings despite300 decoded frames; the raw file is retained and remains excluded under the existing no-warning training preparation rule. See [inventory and hashes](inventory.json) and [summary](summary.json).

Downloads used official IEEE DataPort file links through an existing authenticated Chrome session. No cookies, credentials or signed URLs are archived. Raw files remain in the user's local dataset folder and are obtained separately under the [dataset authors' access and attribution terms](https://ieee-dataport.org/open-access/cure-tsd-challenging-unreal-and-real-environment-traffic-sign-detection).

The earlier published models were trained on the recorded subset; **they were not retrained on this expanded collection**. The separate four-source frozen evaluation remains limited to01_05/01_06/01_07/01_08. Acquiring additional files does not retroactively expand that benchmark or establish gains. Preparation tools scan the files present in their input directory: use the archived source inventory to reproduce an older subset, rather than silently mixing the full collection into its manifests.
