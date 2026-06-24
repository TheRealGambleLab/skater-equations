import os
import sys
import logging
import numpy as np

from pathlib import Path
from typing import Callable
from importlib import import_module

from .parse import stateParse
from .simple import simple2module
from .assemble import state2module

class CompilationError(Exception):pass

def find_str(input_str:str,letter:str) -> list[int]:
	return [i for i,j in enumerate(input_str) if j == letter]

def get_interval(event:str) -> list[str]:
	locations = [(x,f"F{i}") for i,x in enumerate(find_str(event,'F'))] + [(x,f"T{i}") for i,x in enumerate(find_str(event,'T'))] + [(x,f"C{i}") for i,x in enumerate(find_str(event,'C'))]
	locations.sort()
	return [f"generator_{locations[0][1]}"]+[f"generator_{locations[i][1]}{locations[i+1][1]}" for i in range(len(locations)-1)]+['generator_terminal']

def compile_event(event:str,function_dir:Path)->bool:
	logger = logging.getLogger('__main__')
	# Import module
	sys.path.append(str(function_dir.resolve()))
	mod = import_module(event)
	logger.debug('import module')

	# Find number of lambdas and tau
	n_v = 1 + event.count('C') + event.count('J')
	n_tau = 1 + event.count('F') + event.count('T') + event.count('C')
	n_jct = ['J'+j for j in event.split('J')[1:]]
	
	# Create parameter array
	Gs = np.random.random(1)[0]
	Gb = np.random.random(1)[0]
	vn = np.random.random(1)[0]
	v = np.random.random(n_v)
	tau = np.arange(n_tau+1,dtype=float)
	critNT = np.arange(n_tau+1,dtype=int)
	pos = np.arange(len(tau),dtype=int)
	time = np.array([0.0,5.0,10.0,15.0,20.0,25.0,30.0,35.0,float('inf')])
	mature = np.random.random(len(time))

	# Import basic functions
	calculateVI:Callable[[np.ndarray],np.ndarray] = mod.calculateVI
	calculateDelta = mod.calculateDelta
	calculateDR:Callable[[np.ndarray,np.ndarray,np.ndarray],np.ndarray] = mod.calculateDR
	zeroCheck:Callable[[np.ndarray],bool] = mod.zeroCheck
	cov:Callable[[np.ndarray,np.ndarray,np.ndarray,float,float,float,np.ndarray,np.ndarray,np.ndarray,np.ndarray,float,float],np.ndarray] = mod.coverage

	# Import junctional functions
	jct:list[Callable[[np.ndarray,np.ndarray,np.ndarray,float,float,float,np.ndarray,np.ndarray,np.ndarray,np.ndarray,float,float,int],np.ndarray]] = [getattr(mod,j) for j in n_jct]

	# Compile functions
	chk = zeroCheck(v)
	vi = calculateVI(v)
	delta = calculateDelta(tau[critNT])
	logger.debug('basic')

	dr = calculateDR(v,vi,tau[critNT])
	if any(dr < 0) or any(dr > 1): raise CompilationError('DR')
	logger.debug('dr')

	# Compile coverage function
	for i in range(len(time)):
		c = cov(pos,tau,critNT,Gs,Gb,vn,v,delta,vi,dr,mature[i],time[i])
	logger.debug('coverage')

	# Compile junction functions
	for j,x in zip(n_jct,jct):
		c = x(pos,tau,critNT,Gs,Gb,vn,v,delta,vi,dr,mature[i],time[i],-1)
		c = x(pos,tau,critNT,Gs,Gb,vn,v,delta,vi,dr,mature[i],time[i],len(tau))
		logger.debug(f'{j}')

	return True

def compile_simple(event:str,function_dir:Path)->bool:
	logger = logging.getLogger('__main__')
	# Import module
	sys.path.append(str(function_dir.resolve()))
	mod = import_module(event)
	logger.debug('import module')

	# Find number of lambdas and tau
	n_v = event.count('C') + event.count('J')
	n_tau = event.count('F')+event.count('T')+event.count('C')
	n_jct = ['J'+j for j in event.split('J')[1:]]

	# Create parameter array
	g = np.random.random(1)[0]
	v = np.random.random(n_v)
	tau = np.arange(n_tau+1,dtype=float)
	critNT = np.arange(n_tau+1,dtype=int)
	pos = np.arange(len(tau),dtype=int)

	# Import basic functions
	calculateVI:Callable[[np.ndarray],np.ndarray] = mod.calculateVI
	calculateDR:Callable[[np.ndarray,np.ndarray,np.ndarray],np.ndarray] = mod.calculateDR
	zeroCheck:Callable[[np.ndarray],bool] = mod.zeroCheck
	cov:Callable[[np.ndarray,np.ndarray,np.ndarray,float,np.ndarray,np.ndarray,np.ndarray,float],np.ndarray] = mod.coverage

	# Import state functions
	f_x:list[Callable[[float,np.ndarray,np.ndarray,float,float,np.ndarray,np.ndarray],float]] = [getattr(mod,f'X{i}') for i in range(len(mod.states))]

	# Import junctional functions
	jct:list[Callable[[np.ndarray,np.ndarray,np.ndarray,float,np.ndarray,np.ndarray,np.ndarray,float,int],np.ndarray]] = [getattr(mod,j) for j in n_jct]

	# Compile function
	chk = zeroCheck(v)
	vi = calculateVI(v)
	logger.debug('basic')

	dr = calculateDR(v,vi,tau[critNT])
	if any(dr < 0) or any(dr > 1): raise CompilationError('DR')
	logger.debug('dr')

	# Compile (and check) functions
	for t in tau:
		x = np.array([f(100.0,v,tau[critNT],t+0.01,t+0.02,vi,dr) for f in f_x])
		if any(x < 0): raise CompilationError('negative state')
		x_sum = sum(x)
		if x_sum < 0.99 or x_sum > 1.01: 
			raise CompilationError('invalid state sum')
	logger.debug('states')

	# Compile coverage function
	c = cov(pos,tau,critNT,g,v,vi,dr,5.0)
	logger.debug('coverage')

	# Compile junction functions
	for j,x in zip(n_jct,jct):
		c = x(pos,tau,critNT,g,v,vi,dr,5.0,-1)
		c = x(pos,tau,critNT,g,v,vi,dr,5.0,len(tau))
		logger.debug(f'{j}')

	return True

def compile(event:str,function_dir:Path,write_event:bool,simple:bool,max_splice:int=10)->bool:
	logger = logging.getLogger('__main__')
	logger.info(f"Job:\t{os.environ.get('SLURM_JOB_ID', None)}")
	logger.info(f"Event:\t{event}")

	fun_path = function_dir / f"{event}.py"
	if fun_path.exists():
		logger.debug('module already written')
	elif write_event:
		if simple:
			# Check if module has cleavage in conflict with splicing
			s = ''.join(event.split('C')[1:])
			if 'F' in s or 'T' in s: return False
		if event.count('J') > max_splice: return False
		stateID = stateParse(event,merge_cps = not simple)
		logger.debug('parsed')
		if simple:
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
