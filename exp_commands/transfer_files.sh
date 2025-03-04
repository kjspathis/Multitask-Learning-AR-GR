# Transfer files from remote server to local pc
scp -P 2222 -r kspathis@n12halki.cs.ntua.gr:/home/kspathis/workspace /Users/kspathis/Documents/vs_code_space/mid_transfer_step

# Transfer files from local pc to remote server
scp -P 2222 -r /Users/kspathis/Documents/vs_code_space/mid_transfer_step kspathis@n12halki.cs.ntua.gr:/home/kspathis/workspace


# --------------------------------------------- #
scp -P 2222 -r kspathis@n12halki.cs.ntua.gr:/home/kspathis/models "/Volumes/One Touch/0223_exps/models"
scp -P 2222 -r kspathis@n12halki.cs.ntua.gr:/home/kspathis/dumps "/Volumes/One Touch/0223_exps/dumps"
scp -P 2222 -r kspathis@n12halki.cs.ntua.gr:/home/kspathis/training_stats "/Volumes/One Touch/0223_exps/training_stats"

scp -P 2222 -r kspathis@n12halki.cs.ntua.gr:/home/kspathis/workspace/TIAGo /Users/kspathis/Documents/vs_code_space/Real-Time-GesRec

scp -P 6666 -r /Users/kspathis/Documents/vs_code_space/llama kspathis@n12halki.cs.ntua.gr:/home/kspathis/llama

scp -P 6666 -r /Users/kspathis/Documents/temporary/images/project_x.png kspathis@n12halki.cs.ntua.gr:/home/kspathis/llama/images

# --------------------------------------------- #
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/kjspa_git_keys