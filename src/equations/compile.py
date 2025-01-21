import os
import sys
import yaml
import logging
import argparse
import numpy as np

from pathlib import Path
from typing import Callable
from importlib import import_module

from .parse import stateParse
from .simple import simple2module
from .assemble import state2module

def find_str(input_str:str,letter:str) -> list[int]:
	return [i for i,j in enumerate(input_str) if j == letter]

def get_interval(event:str) -> list[str]:
	locations = [(x,f"F{i}") for i,x in enumerate(find_str(event,'F'))] + [(x,f"T{i}") for i,x in enumerate(find_str(event,'T'))] + [(x,f"C{i}") for i,x in enumerate(find_str(event,'C'))]
	locations.sort()
	return [f"generator_{locations[0][1]}"]+[f"generator_{locations[i][1]}{locations[i+1][1]}" for i in range(len(locations)-1)]+['generator_terminal']

def compile_event(event:str,function_dir:Path)->None:
	logger = logging.getLogger('__main__')
	# Import module
	sys.path.append(str(function_dir.resolve()))
	mod = import_module(event)
	logger.debug('import module')

	# Find number of lambdas and tau
	n_v = 1 + event.count('C') + event.count('J')
	n_tau = event.count('F')+event.count('T')+event.count('C')
	
	# Create parameter array
	Gs = np.random.random(1)[0]
	Gb = np.random.random(1)[0]
	vn = np.random.random(1)[0]
	v = np.random.random(n_v)
	critTau = np.arange(n_tau) + 0.5
	tau = np.arange(n_tau+1)+0.6
	time = np.array([0.0,5.0,10.0,15.0,20.0,25.0,30.0,35.0,float('inf')])
	mature = np.random.random(len(time))

	# Import list of generator functions
	generators = get_interval(event)

	# Import basic functions
	calculateVI = mod.calculateVI
	calculateDelta = mod.calculateDelta
	calculateDR = mod.calculateDR
	zeroCheck = mod.zeroCheck

	# Compile functions
	chk = zeroCheck(v)
	vi = calculateVI(v)
	delta = calculateDelta(critTau)
	logger.debug('basic')

	dr = calculateDR(v,critTau)
	logger.debug('dr')

	# Import generators
	for g in generators:
		# Import generator and compile
		gen_name = getattr(mod,g)
		solution = [x for x in gen_name(Gs,Gb,vn,v,critTau,tau,time,delta,vi,dr,mature)]
		logger.debug(g)
	
	return True

def compile_simple(event:str,function_dir:Path)->bool:
	logger = logging.getLogger('__main__')
	# Import module
	sys.path.append(str(function_dir.resolve()))
	mod = import_module(event)
	logger.debug('import module')

	# Find number of lambdas and tau
	n_v = 1 + event.count('C') + event.count('J')
	n_tau = event.count('F')+event.count('T')+event.count('C')
	n_jct = ['J'+j for j in event.split('J')[1:]]

	# Create parameter array
	g = np.random.random(1)[0]
	v = np.random.random(n_v)
	tau = np.arange(n_tau*2+1)
	critNT = np.array([2*i for i in range(n_tau)])
	pos = np.array([0,-1])

	# Import basic functions
	calculateVI:Callable[[np.ndarray],np.ndarray] = mod.calculateVI
	calculateDR:Callable[[np.ndarray,np.ndarray],np.ndarray] = mod.calculateDR
	zeroCheck:Callable[[np.ndarray],bool] = mod.zeroCheck
	cov:Callable[[np.ndarray,np.ndarray,np.ndarray,float,np.ndarray,np.ndarray,np.ndarray,float,float],np.ndarray] = mod.coverage

	# Import junctional functions
	jct:list[Callable[[float,np.ndarray,np.ndarray,float,float,np.ndarray,np.ndarray],np.ndarray]] = [getattr(mod,j) for j in n_jct]

	# Compile function
	chk = zeroCheck(v)
	vi = calculateVI(v)
	logger.debug('basic')

	dr = calculateDR(v,tau[critNT])
	logger.debug('dr')

	c = cov(pos,tau,critNT,g,v,vi,dr,0.0,5.0)
	logger.debug('coverage')

	for j,x in zip(n_jct,jct):
		c = x(g,v,tau[critNT],tau[pos[0]],tau[pos[1]],vi,dr)
		logger.debug(f'{j}')

	return True

def compile(event:str,function_dir:Path,write_event:bool,simple:bool)->None:
	logger = logging.getLogger('__main__')
	logger.info(f"Job:\t{os.environ.get('SLURM_JOB_ID', None)}")
	logger.info(f"Event:\t{event}")

	fun_path = function_dir / f"{event}.py"
	if fun_path.exists():
		logger.debug('module already written')
	elif write_event:
		stateID = stateParse(event)
		logger.debug('parsed')
		if simple:
			# Check if module has cleavage in conflict with splicing
			s = ''.join(event.split('C')[1:])
			if 'F' in s or 'T' in s: return False
			simple2module(stateID,function_dir)
		else:
			state2module(stateID,function_dir)
		del stateID
		logger.debug('wrote module')
	else: return False

	if simple:
		return compile_simple(event,function_dir)
	else:
		return compile_event(event,function_dir)
