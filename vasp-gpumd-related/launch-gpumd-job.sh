#!/bin/bash
### ./launch-gpumd-job.sh		FOR 东方超算的slurm作业调度
### nohup ./launch-gpumd-job.sh  		# FOR yassevers的8 v100服务器

cwd=`pwd`
nep_dest="$HOME/PATH-TO-NEP-FILE"						# Mandatory Argument. "$nep_dest" specifies an exact path of nep file
code="$HOME/PATH-TO-GPUMD-CODE"							# Mandatory Argument, "$code" specifies an exact path of gpumd code							
stru_dir="$cwd/DIRE-TO-STRUCTURE"

is=(XX YY ZZ)                               			# Mandatory Argument, which is used to map structure name or job name
for i in ${!is[*]}
do
	js=(XX2 YY2 ZZ2)									# Mandatory Argument, which is 2nd-level, for mapping structure name or job name
	for j in ${!js[*]}
	do
		ks=(XX3 YY3 ZZ3)								# Mandatory Argument, which is 3rd-level, for mapping structure name or job name
		for k in ${!ks[*]} 
		do
			jn="JOB-NAME"								# Mandatory Argument, naming a jobname, probably $is[i], $js[j], $ks[k]-related 
			mkdir -p $jn
			cd $jn
			
			#model.xyz
			stru_n="STRU-FILE"							# Mandatory Argument, refering to structure name, probably $is[i], $js[j], $ks[k]-related 
			cp $stru_dir/$stru_n ./model.xyz
			
			#run.in										# Mandatory, for run.in generation
			cat > run.in << !
XXXXXXXXXXX
........
XXXXXXXXXX
!
			#sbatch script								# Mandatory, for job launching
#			cat > submit-gpumd-job.sbatch <<!			# FOR SLURM
#YYYYYYYYY
#.........
#YYYYYYYYY
#!
#			sbatch submit-gpumd-job.sbatch
			
			source $HOME/.yasconf/yasfunclib.sh		# FOR YASSERVERS
			yasrun_with_gpu $code > gpumd.out 2>&1 &		# FOR YASSERVERS这一多卡情况；yasrun_with_gpu函数放在了$HOME/.yasconf/yasfunclib.sh，详情去si-launch-gpumd-job.sh中参阅

			cd $cwd
			echo ">>>>>>>>>>>>> ${is[i]} | ${js[j]} | ${ks[k]} <<<<<<<<<<<<<<<<<"
			sleep 1s
		done
	done
done
