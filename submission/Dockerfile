FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir --timeout 120 --retries 5 torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir 'numpy==1.26.4' falcon-challenge==1.0.2
COPY TCN /app/TCN
COPY submission /app/submission
COPY submission_artifacts /app/submission_artifacts
ARG TASK=m1
ARG MODEL_VARIANT=""
ENV PREDICTION_PATH=/submission/submission.csv PREDICTION_PATH_LOCAL=/tmp/submission.pkl GT_PATH=/tmp/ground_truth.pkl EVAL_DATA_PATH=/dataset/evaluation_data
ENV EVALUATION_LOC=remote SPLIT=${TASK} PHASE=test BATCH_SIZE=1 MODEL_SUFFIX=${MODEL_VARIANT}
CMD ["/bin/bash", "-c", "python -m submission.run --evaluation $EVALUATION_LOC --task $SPLIT --phase $PHASE --model /app/submission_artifacts/${SPLIT}${MODEL_SUFFIX}.pt --batch-size $BATCH_SIZE"]
