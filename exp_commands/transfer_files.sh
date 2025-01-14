# Transfer files from remote server to local pc
scp -P 2222 -r kspathis@n12halki.cs.ntua.gr:/home/kspathis/workspace /Users/kspathis/Documents/vs_code_space/mid_transfer_step

# Transfer files from local pc to remote server
scp -P 2222 -r /Users/kspathis/Documents/vs_code_space/mid_transfer_step kspathis@n12halki.cs.ntua.gr:/home/kspathis/workspace


# --------------------------------------------- #
scp -P 2222 -r kspathis@n12halki.cs.ntua.gr:/home/kspathis/models "/Volumes/One Touch/0111_exps"

scp -P 2222 -r kspathis@n12halki.cs.ntua.gr:/home/kspathis/workspace/TIAGo /Users/kspathis/Documents/vs_code_space/Real-Time-GesRec
