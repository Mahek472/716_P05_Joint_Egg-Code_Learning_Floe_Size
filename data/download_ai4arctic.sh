#!/bin/bash
#SBATCH --job-name=ai4arctic_dl
#SBATCH --partition=xfer
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=24:00:00
#SBATCH --output=ai4arctic_dl.%j.out
# AI4Arctic raw dataset (Figshare 21284967, ~261 GB): download, check MD5, extract.
# sbatch download_ai4arctic.sh

set -u
GROUP=$(groups | awk '{print $1}')
DEST=/share/$GROUP/$USER/ai4arctic_raw
mkdir -p "$DEST/zips" "$DEST/nc"
cd "$DEST" || exit 1
echo "Destination: $DEST"
df -h "/share/$GROUP" | tail -1

# name  figshare_file_id  md5
cat > files.txt <<'EOF'
S1A_20180108T184332_20181004T154442.zip 37849752 6863f4472faeaa89b85d0ad1bb65715b
S1A_20210814T211341_20211225T121019.zip 37850358 8a0354525d3d312796e214fd8017a591
S1A_20210426T114547_20210814T211241.zip 37885470 108b5720ca4c5eb2d1219eaa6da4e18b
S1A_20201210T212044_20210421T082208.zip 37885503 fafe62eb98cfa2f6dc2004176e15c708
S1A_20200626T104258_20201203T082821.zip 37885554 e923e4d6c943cd385659e24aec64ad05
S1A_20190826T152818_20191121T203549.zip 37885674 bc6367bcf9560c7b5e2471eb7450336a
S1B_20211108T120121_20211222T105953.zip 37885857 24149a44dddaeaddadf39497337e421a
S1B_20210812T123108_20211105T193931.zip 37886058 d75f96dc16c47a4caca52cb3da798460
S1B_20210519T115303_20210806T194740.zip 37886202 17f8ab51431df6a10a489154ca3369eb
S1B_20210129T103213_20210503T104433.zip 37886397 7777e324178cbd7de9907b632eb81995
S1B_20201012T175622_20210124T214547.zip 37886529 9f9f706463da5a83ef9c59633c87de4e
S1B_20200726T184242_20201012T175522.zip 37886700 dfe902c8936ec2618f46f7272a1b6013
S1B_20190721T210442_20191028T132259.zip 37887045 59e7ec5e9e40e9c6339ad844ce5973c6
S1B_20190115T112815_20190707T212001.zip 37887312 516c49b963f78db320a1c1c378399259
S1B_20180903T082625_20181231T110720.zip 37887618 99d0609f03936913248b7e2f7b10a3e3
S1B_20180122T205424_20180902T124300.zip 37887678 f04341f05a3b63e7ff9bb8d61c7b83f0
S1A_20190419T203541_20190823T114541.zip 38619308 95b3a6ee641cc7881ebc61b65f559274
S1B_20191028T132359_20200714T184241.zip 38619455 d98d0fe564e52b9b1990ed815452c6ce
added_v2.zip 38619743 621461f8f9c629f1bcb4c6078fc8531c
S1A_20191201T205227_20200619T122818.zip 39227555 c7770dcd88d9d2754e5d512a31a9bca0
S1A_20181018T121002_20190415T211043.zip 39239951 9c30512c2656882436e02496636ab251
EOF

[ -f manual.pdf ] || curl -sSL -o manual.pdf https://ndownloader.figshare.com/files/38640902

fetch() {
    name=$1; id=$2; md5=$3
    done_flag="$DEST/zips/$name.done"
    if [ -f "$done_flag" ]; then echo "[skip] $name already extracted"; return 0; fi
    zip="$DEST/zips/$name"
    t0=$(date +%s)
    for try in 1 2 3 4 5 6 7 8; do
        curl -sSL --fail -C - --connect-timeout 60 --speed-limit 100000 --speed-time 120 -o "$zip" "https://ndownloader.figshare.com/files/$id" && break
        echo "[retry $try] $name"; sleep $((try * 20))
    done
    got=$(md5sum "$zip" | awk '{print $1}')
    if [ "$got" != "$md5" ]; then
        echo "[FAIL] $name md5 mismatch ($got) - deleting, resubmit to retry"; rm -f "$zip"; return 1
    fi
    if unzip -q -n "$zip" -d "$DEST/nc"; then
        rm -f "$zip"; touch "$done_flag"
        echo "[ok] $name in $(( ($(date +%s) - t0) / 60 )) min"
    else
        echo "[FAIL] $name unzip error (zip kept)"; return 1
    fi
}
export -f fetch; export DEST

xargs -P 4 -L 1 bash -c 'fetch "$0" "$1" "$2"' < files.txt

echo "---"
echo "zips finished: $(ls zips/*.done 2>/dev/null | wc -l) / 21"
echo "scenes:        $(find nc -name '*.nc' | wc -l)  (expected 512: 197 CIS, 315 DMI)"
du -sh nc
