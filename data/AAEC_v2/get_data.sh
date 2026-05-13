
python3 ./data/AAEC_V2/get_data_from_TACL.py
python3 ./data/AAEC_V2/get_EDU_merge_logits.py


if [ ! -d "./data/AAEC_V2/cleaned_data/" ]; then
    mkdir ./data/AAEC_V2/cleaned_data/
    echo "make new folder ./data/AAEC_V2/cleaned_data/"
fi


if [ -e "./data/AAEC_V2/aaec_EDU_logits_dev.json" ] && \
   [ -e "./data/AAEC_V2/aaec_EDU_logits_test.json" ] && \
   [ -e "./data/AAEC_V2/aaec_EDU_logits_train.json" ]; then
    mv ./data/AAEC_V2/aaec_EDU_logits_dev.json ./data/AAEC_V2/cleaned_data/data.dev.json
    mv ./data/AAEC_V2/aaec_EDU_logits_train.json ./data/AAEC_V2/cleaned_data/data.train.json
    mv ./data/AAEC_V2/aaec_EDU_logits_test.json ./data/AAEC_V2/cleaned_data/data.test.json
else
    echo "some files does not exist!"
fi

