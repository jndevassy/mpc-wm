docker rmi -f $(docker images -f "dangling=true" -q)
mkdir -p ~/resr/resr_logs
rm ~/resr/resr_logs/mpcwmserver.log 2> /dev/null
docker kill mpcwmserver 2> /dev/null || echo "no prev container found"
echo "re-starting container..."


docker build -t mpcwmserver:latest . && \
    docker run -it --rm --gpus=all --name mpcwmserver \
        --ipc=host --privileged \
        --add-host=host.docker.internal:host-gateway \
        -p 7796:8080 \
        -e TORCH_HOME=/opt/torch_home \
        -e HF_HOME=/opt/hf_home \
        -v ~/.cache/clip:/root/.cache/clip \
        -v ~/.cache/torch:/opt/torch_home \
        -v ~/.cache/huggingface:/opt/hf_home \
        -v ~:/opt/home \
        -v ~/resr/resr_models/mpcwm:/opt/ml/models \
        -v /media/bristol1/WD3TB/RESR/mpcwm:/data/external \
        mpcwmserver:latest \
        2>&1 | tee ~/resr/resr_logs/mpcwmserver.log

