#!/bin/bash

cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
cd ../..

title() {
	sharps="#################################"
	printf "\n%s\n%s\n%s\n" ${sharps} "$1" ${sharps}
}

train_config=AI/train.yaml
output_dir=${OUTPUT_DIR:-"${HOME}/COP_results"}
run_type="formal"
run_name="default"
trial_name="default"

for pre_model in \
	LightGBM:LightGBM \
	XGBoost:XGBoost \
	XGBoost:RandomForest \
	XGBoost:DecisionTree \
	Scikit:CategoricalNB \
	Scikit:SGDClassifier \
	Scikit:Perceptron \
	Scikit:PassiveAggressiveClassifier \
	Scikit:SupportVectorMachine \
	DeepZF:DeepZF \
	COP:COP
do
	title ${pre_model}

	IFS=":" read preprocess model_cls <<<${pre_model}
	model_config=AI/preprocess/${preprocess}/${model_cls}.yaml

	title Train
	case ${model_cls} in
	COP)
		./run.py train \
			--config ${train_config} \
			--train.output_dir ${output_dir}/${run_type}/${run_name} \
			--train.trial_name ${trial_name} \
			--train.num_epochs 33 \
			--train.evaluation_only false \
			--model ${model_config} \
			--dataset.data_dir AI/dataset/formal_data
		;;
	LightGBM | XGBoost | RandomForest | DecisionTree)
		./run.py train \
			--config ${train_config} \
			--train.output_dir ${output_dir}/${run_type}/${run_name} \
			--train.trial_name ${trial_name} \
			--train.batch_size 1000000 \
			--train.num_epochs 1 \
			--train.evaluation_only false \
			--train.device cpu \
			--model ${model_config} \
			--dataset.data_dir AI/dataset/formal_data
		;;
	DeepZF)
		./run.py train \
			--config ${train_config} \
			--train.output_dir ${output_dir}/${run_type}/${run_name} \
			--train.trial_name ${trial_name} \
			--train.batch_size 1000000 \
			--train.num_epochs 1 \
			--train.evaluation_only false \
			--model ${model_config} \
			--dataset.data_dir AI/dataset/formal_data
		;;
	PassiveAggressiveClassifier | Perceptron | SDGClassifier | SupportVectorMachine)
		./run.py train \
			--config ${train_config} \
			--train.output_dir ${output_dir}/${run_type}/${run_name} \
			--train.trial_name ${trial_name} \
			--train.batch_size 100000 \
			--train.evaluation_only false \
			--model ${model_config} \
			--dataset.data_dir AI/dataset/formal_data
		;;
	CategoricalNB)
		./run.py train \
			--config ${train_config} \
			--train.output_dir ${output_dir}/${run_type}/${run_name} \
			--train.trial_name ${trial_name} \
			--train.batch_size 100000 \
			--train.num_epochs 1 \
			--train.evaluation_only false \
			--model ${model_config} \
			--dataset.data_dir AI/dataset/formal_data
		;;
	*)
		./run.py train \
			--config ${train_config} \
			--train.output_dir ${output_dir}/${run_type}/${run_name} \
			--train.trial_name ${trial_name} \
			--train.evaluation_only false \
			--model ${model_config} \
			--dataset.data_dir AI/dataset/formal_data
		;;
	esac
done
