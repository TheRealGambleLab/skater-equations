### SKaTER State Assemble ###
# Assembles the solutions to SKaTER state equations

import numpy as np
from pathlib import Path

from .parse import StateID
from .assemble import JumpProb, simplify
from .substitute import p_sub


def cSub(jumpList):
	"""cSub performs substitutions for the constant C in funSub 
	localV is imported as jumpList"""
	if len(jumpList) == 0: return 'G'
	
	# Divide by all states
	output = f'(G/({'*'.join(f"VI[{i}]" for i in jumpList)}))'
	
	# Subtract all states
	for i in range(1,len(jumpList)):
		output += f'-({cSub(jumpList[:i])}/({'*'.join(f"(VI[{j}]-VI[{jumpList[i-1]}])" for j in jumpList[i:])}))'

	# Return solution
	return f'({output})'

def probSub(probList,Veye,Vmat,delta,pseudoEnter = False,pseudoExit = False):
	"""probSub takes the probabilities from a list of probability connections and converts it into a mathematical string"""
	if pseudoEnter:
		delta_str = f'(tau_0-critTau[{delta}])'
	elif pseudoExit:
		delta_str = '(tau_1-tau_0)'
	else:
		delta_str = f'd[{delta}]'

	probString = p_sub(probList,Vmat-1,delta_str)

	return probString

def drSub(stateID:StateID,stateProb:list[list[list[int]]]):
	""" A function to turn probability paths and integrated forms into abstract output strings. """
	n_X = len(stateID.Veye)

	# Preallocate dr list
	dr_list = ['']*n_X
	state_tau = -1*np.ones(n_X,dtype=int)
	dr_list[0] = '1' # probability of entering state 0 is 1
	for i in range(len(stateID.dr)): #only probabilities that are exited by extension are needed for calculations
		# Note: this will cause problems if trying to find coverage downstream of final ...e using pseudo-states because won't have probabilities. 
		s = stateID.dr[i][0] #get current state (state exiting)
		s2 = stateID.dr[i][1] # get state entering
		tau = stateID.dr[i][2] #get current tau
		state_tau[s] = tau-1
		state_tau[s2] = tau
		
		# Probability of entering S and remaining in S.
		if len(dr_list[s]) > 0: # state is accessible by extension
			probList = f'DR[{s}]'

			# Probability of remaining in state
			if len(stateID.Veye[s])>0: #check if possible to leave the state
				probList += '*' + probSub([s],stateID.Veye,stateID.Vmat,tau)

			probList += ' + '
		else: # the state is only accessible by splicing/clevage. 
			probList = ''

		# Probability of entering S by splicing
		if len(stateProb[s])>0: # check if there are entering jumps
			for x in stateProb[s]: #loop through all jump paths that enter the state S. 
				if len(dr_list[x[0]]) > 0:
				#if (x[0],StateID.tau2crit[tau-1]) in DRString.keys(): #check if entering state exists
					probList += f'DR[{x[0]}]*{probSub(x,stateID.Veye,stateID.Vmat,tau)} + '

		dr_list[s2] = ('(' + probList[:-3] +')')

	# Allocate pseudo-state dr list
	# NOTE EXCEPTION SPECIFICALLY FOR C0-BASED CASES
	state_tau[state_tau < 0] = max(state_tau)
	pseudo_list = ['']*n_X
	for i in range(n_X):
		if state_tau[i] < 0: # Skip states that are not nascent
			continue
		else: # Find tau for entering the pseudo-state interval
			enter = stateID.tau2crit[state_tau[i]]
				
		# Get probability of entering state by elongation
		if len(dr_list[i]) > 0: # Check if it is possible to enter state by elongation
			probStringEnter = f'DR[{i}]'
			# Get probability of leaving after entering before reaching tau_0
			if len(stateID.Veye[i])>0: # check if possible to exit by splicing/cleavage
				if len(probStringEnter) == 0:
					#NOTE: Not sure if this needs to exist.
					probStringEnter += probSub([i],stateID.Veye,stateID.Vmat,enter,pseudoEnter=True)
				else:
					probStringEnter += '*' + probSub([i],stateID.Veye,stateID.Vmat,enter,pseudoEnter=True)
			probStringEnter += ' + '
		else: probStringEnter = ''

		# Add probability of entering state by jump before tau_0
		if len(stateProb[i])>0: # check if there are entering jumps
			for y in stateProb[i]: # loop through each probability path.
				# If the state does not exist, then it has no mRNA immediately eligable to splice into the child state. mRNA that would move into the child state are captured in other multi-jump paths.
				if len(dr_list[y[0]]) > 0:
				#	probStringEnter += probSub(y,stateID.Veye,stateID.Vmat,enter,pseudoEnter = True) + ' + '
				#else:
					probStringEnter += f'DR[{y[0]}]*{probSub(y,stateID.Veye,stateID.Vmat,enter,pseudoEnter = True)} + '

		# Save to pseudoDR
		if len(probStringEnter) > 3:
			pseudo_list[i] += f'({probStringEnter[:-3]})'
	return state_tau,dr_list,pseudo_list

def funcSub(path,veye,state_tau):
	""" A function to calculate steady state """
	zeroError=[]

	if len(veye[path[-1]]) == 0 and state_tau[path[-1]]>=0 : #dy = f(x)
		# there are exits/entrances by extension but no splicing events
		# Add first part of equation
		# Solve direct integration of dr(t) separately
		if len(path) == 1:
			return '(G*(tau_1-tau_0))',zeroError
		else:
			compString = f'(G*(tau_1-tau_0))/({'*'.join(f"VI[{i}]" for i in path[:-1])})'

		# Subtract second part of equation
		for i in range(1,len(path)-1):
			for j in path[i:-1]:
				zeroError.append(f'VI[{j}]-VI[{path[i-1]}]')
			compString += f'-(({cSub(path[:i])})/(VI[{path[i-1]}]{''.join(f"*(VI[{j}]-VI[{path[i-1]}])" for j in path[i:-1])}))*(1-exp(-VI[{path[i-1]}]*(tau_1-tau_0)))'
		
		# Subtract third part of equation
		compString += f'-(({cSub(path[:-1])})/VI[{path[-2]}])*(1-exp(-VI[{path[-2]}]*(tau_1-tau_0)))'
	elif len(veye[path[-1]]) > 0:# and state_tau[path[-1]] >= 0 : # dy = -vy + f(x)
		compString = f'(G/({'*'.join(f"VI[{i}]" for i in path)}))'

		# Subtract second part of equation
		for i in range(1,len(path)):
			for j in path[i:]:
				zeroError.append(f'VI[{j}]-VI[{path[i-1]}]')
			compString += f'-(({cSub(path[:i])})/({'*'.join(f"(VI[{j}]-VI[{path[i-1]}])" for j in path[i:])}))*exp(-VI[{path[i-1]}]*(tau_1-tau_0))'
		
		# Subtract third part of equation
		compString += f'-(({cSub(path)})*exp(-VI[{path[-1]}]*(tau_1-tau_0)))'

	return f'({compString})',zeroError

def write_junction(y:list[list[int]], interval_idx:int, suffix:str, indent:str) -> str:
	cache_tau = f't{interval_idx}{suffix}'
	cache_c = f'c{interval_idx}{suffix}'
	out:list[str] = []
	if len(y[0]+y[1]+y[2]) == 0:
		return f'{indent}out[i] = np.nan\n'
	out.append(f'{indent}if {cache_tau} != tau[n]:\n')
	out.append(f'{indent}\t{cache_tau} = tau[n]\n')
	out.append(f'{indent}\ttau0 = {cache_tau}\n{indent}\ttau1 = {cache_tau}+label\n')
	unspliced = '+'.join(f'X{x}(G,v,critTau,tau0,tau1,VI,DR)' for x in y[0]+y[1])
	spliced = '+'.join(f'X{x}(G,v,critTau,tau0,tau1,VI,DR)' for x in y[2])
	out.append(f'{indent}\tunspliced = {unspliced or "0.0"}\n')
	out.append(f'{indent}\tspliced = {spliced or "0.0"}\n')
	out.append(f'{indent}\ttotal = spliced + unspliced\n')
	out.append(f'{indent}\tif total <= 0: {cache_c} = np.nan\n')
	out.append(f'{indent}\telse: {cache_c} = spliced/total\n')
	out.append(f'{indent}out[i] = {cache_c}\n')
	return ''.join(out)

def simple2module(stateID:StateID,function_dir:Path,intermediate_steps:bool=True,separate_functions:bool=True) -> None:
	""" State2module converts StateID into a file with the completed equations as rolled out separate njit functions
	flags: fullDocumentation - print abstract forms of all state functions
	"""
	# Get a list of all connections between states
	n_X = len(stateID.Veye)
	stateProb = [ [] for _ in range(n_X)] # list of probability paths connecting pseudo-states to each other.
	for i in range(n_X): # get list of connections for each state
		JumpProb(stateProb,stateID.Vmat,[i])

	# Get probabilty of entering each base state by extension
	state_tau,dr_list,pseudo_list = drSub(stateID,stateProb)

	# Create array to store equations
	stateFun = [{'ops':[],'return':''} for _ in range(n_X)]
	zeroError = []

	#NOTE: THIS SETUP ONLY WORKS FOR EVENTS BASED ON C0
	state_tau[state_tau < 0] = max(state_tau)

	# Find equations for each nascent state
	for i in range(n_X):
		# Get probability of entering state before tau_0 and remaining in state
		temp = funcSub([i],stateID.Veye,state_tau)
		funString = f'({pseudo_list[i]}*{temp[0]}) + '
		zeroError.extend(temp[1])
		stateFun[i]['ops'].append(f'tau_0 = max(tau0,critTau[{stateID.tau2crit[state_tau[i]]}])')
		stateFun[i]['ops'].append(f'tau_1 = max(tau1,critTau[{stateID.tau2crit[state_tau[i]]}])')
		try:
			stateFun[i]['ops'].append(f'tau_1 = min(tau_1,critTau[{stateID.tau2crit[state_tau[i]+1]}])')
		except (IndexError,KeyError):
			pass
		# Add probability of entering state by a jump
		for x in stateProb[i]:
			coefs = ''.join(f'*v[{int(stateID.Vmat[x[j-1],x[j]])-1}]' for j in range(1,len(x)))
			temp = funcSub(x,stateID.Veye,state_tau)
			funString += f'({pseudo_list[x[0]]}{coefs}*{temp[0]}) + '
			zeroError.extend(temp[1])
		
		stateFun[i]['return'] = funString[:-3]

	# Create File
	out_path = function_dir / f'{stateID.ID}.py'
	file = open(out_path,'w')

	# Write variables from StateID
	file.write(f'### State ID {stateID.ID}\n')

	# Initialize 
	file.write('# Initialize \n')
	file.write('import numpy as np \n')
	file.write('from math import exp \n')
	file.write('from numba import njit \n')

	file.write('\n')

	# Write list of all variables:
	tag = '@njit(cache=True)\n'

	# Write documentation
	file.write('"""')
	file.write('### Variables: \n')
	file.write('# Lambdas \n')
	file.write('G  - number of active transcription sites\n')
	file.write('vi  - ith splicing/cleavage rate. Splicing rates are ordered by J (with J0_0 as v0). Clevage rates are then added by site (v(C0) < v(C1) \n')
	file.write('VIi - sum of lambdas from ith row/column of the identity matrix of Vmat \n\n')
	file.write('"""\n') #close documentation
	
	file.write('# Function States\n')
	file.write(f'states = {stateID.eventKey}\n\n')

	file.write('# Calculate variables \n')
	file.write(tag)
	file.write('def calculateVI(v):\n')
	file.write(f'\tVI = np.zeros({len(stateID.Veye)})\n')
	for i in range(len(stateID.Veye)):
		if len(stateID.Veye[i]) > 0:
			temp = f'\tVI[{i}]='
			temp2 = ''
			for j in stateID.Veye[i]:
				temp2 += f'v[{j-1}]+'
			temp += temp2[:-1] + '\n'
			file.write(temp)
	file.write('\treturn VI \n')

	# Calculate delta
	file.write(tag)
	file.write('def calculateDelta(critTau):\n')

	n_tau = max(np.transpose(stateID.dr)[2])+1
	file.write(f'\td = np.zeros({n_tau})\n')
	for i in range(1,n_tau):
		file.write(f'\td[{i}]= critTau[{stateID.tau2crit[i]}]-critTau[{stateID.tau2crit[i-1]}]\n')
	file.write('\treturn d\n')
	file.write('\n')

	file.write(tag)
	file.write('def calculateDR(v,VI,critTau):\n')
	file.write('\td = calculateDelta(critTau)\n')
	file.write(f'\tDR = np.zeros({len(dr_list)})\n')
	if intermediate_steps:
		df_dict = {f'DR[{i}]':x for i,x in enumerate(dr_list) if len(x)>0}
		for y,x in simplify(df_dict).items():
			file.write(f'\t{x} = {y}\n')
	else:	
		for i in range(len(dr_list)):
			if len(dr_list[i]) > 0:
				file.write(f'\tDR[{i}] = {dr_list[i]}\n')
	file.write('\treturn DR\n')
	file.write('\n')
		
	# Add logic check for divide by zero
	zeroError = [*set(zeroError)]
	file.write('# Divide by Zero Check \n')
	file.write(tag)
	file.write('def zeroCheck(v,minVal=10**-20):\n')
	file.write('\tVI = calculateVI(v)\n')
	temp = '\treturn '
	if len(zeroError) < 1:
		file.write(temp+'True\n')
	else:
		for i in range(len(zeroError)):
			temp += '(abs('+zeroError[i]+')>minVal) and '
		file.write(temp[:-5]+'\n')
	file.write('\n')

	# Write Functions for each state
	file.write('# Equations\n')
	for i,x in enumerate(stateFun):
		file.write(tag)
		file.write(f'def X{i}(G,v,critTau,tau0,tau1,VI,DR):\n')
		for y in x['ops']:
			file.write(f'\t{y}\n')
		file.write('\tif tau_0 >= tau_1: return 0.0\n')
		if intermediate_steps:
			for z,y in simplify({"output":x["return"]}).items():
				if y == 'output': break
				file.write(f'\t{y} = {z}\n')
			file.write(f"\treturn {z}")
		else: file.write(f'\treturn {x["return"]}\n')
		file.write('\n')
	
	# Write junctions
	for j,jctrep in stateID.junctReport.items():
		relaxed_jctrep = stateID.junctReportRelaxed[j]
		jct_stop_idx = stateID.jctStopIdx[j]
		file.write('\n'+tag)
		file.write(f'def {j}(pos,tau,critN,G,v,VI,DR,label,spliceout_distance=-1):\n')
		file.write('\tcritTau = tau[critN]\n')
		file.write('\tout = np.zeros(len(pos))\n')
		for i in range(len(stateID.covIntervals)+1):
			file.write(f'\tt{i} = np.nan\n\tc{i} = np.nan\n')
			if jctrep[i] != relaxed_jctrep[i]:
				file.write(f'\tt{i}r = np.nan\n\tc{i}r = np.nan\n')
		file.write('\tfor i,n in enumerate(pos):\n')
		file.write('\t\tif n < critN[0]:\n\t\t\tout[i] = np.nan\n')
		for i,y in enumerate(jctrep[:-1]):
			relaxed_y = relaxed_jctrep[i]
			file.write(f'\t\telif n < critN[{i+1}]:\n')
			if y == relaxed_y:
				file.write(write_junction(y, i, '', '\t\t\t'))
			else:
				file.write(f'\t\t\tif 0 <= n - critN[{jct_stop_idx}] <= spliceout_distance:\n')
				file.write(write_junction(relaxed_y, i, 'r', '\t\t\t\t'))
				file.write('\t\t\telse:\n')
				file.write(write_junction(y, i, '', '\t\t\t\t'))
		y = jctrep[-1]
		relaxed_y = relaxed_jctrep[-1]
		i = len(stateID.covIntervals)
		file.write(f'\t\telse:\n')
		if y == relaxed_y:
			file.write(write_junction(y, i, '', '\t\t\t'))
		else:
			file.write(f'\t\t\tif 0 <= n - critN[{jct_stop_idx}] <= spliceout_distance:\n')
			file.write(write_junction(relaxed_y, i, 'r', '\t\t\t\t'))
			file.write('\t\t\telse:\n')
			file.write(write_junction(y, i, '', '\t\t\t\t'))
		file.write('\treturn out\n')

	# Write coverage
	file.write('\n'+tag)
	file.write('def coverage(pos,tau,critN,G,v,VI,DR,label):\n')
	file.write('\tcritTau = tau[critN]\n')
	file.write('\tout = np.zeros(len(pos))\n')
	for i in range(len(stateID.covIntervals)+1):
		file.write(f'\tt{i} = np.nan\n\tc{i} = np.nan\n')
	file.write('\tfor i,n in enumerate(pos):\n')
	file.write('\t\tif n < critN[0]:\n\t\t\tout[i] = 0\n')
	for i,c in enumerate(stateID.covIntervals):
		file.write(f'\t\telif n < critN[{i+1}]:\n')
		file.write(f'\t\t\tif t{i} != tau[n]:\n')
		file.write(f'\t\t\t\tt{i} = tau[n]\n')
		file.write(f'\t\t\t\ttau0 = t{i}\n\t\t\t\ttau1 = t{i}+label\n')
		x = list(set(stateID.nascentAddCov[i]+stateID.intermediateAddCov[i]+stateID.matureAddCov[i]+stateID.pseudoCov[i]))
		out = ''.join(f'X{j}(G,v,critTau,tau0,tau1,VI,DR)+' for j in x)
		file.write(f'\t\t\t\tc{i} = {out[:-1]}\n')
		file.write(f'\t\t\tout[i] = c{i}\n')
	
	file.write('\t\telse:\n')
	file.write(f'\t\t\tif t{len(stateID.covIntervals)} != tau[n]:\n')
	file.write(f'\t\t\t\tt{len(stateID.covIntervals)} = tau[n]\n')
	file.write(f'\t\t\t\ttau0 = t{len(stateID.covIntervals)}\n\t\t\t\ttau1 = t{len(stateID.covIntervals)}+label\n')
	x = list(set(stateID.nascentAddCov[-1]+stateID.intermediateAddCov[-1]+stateID.matureAddCov[-1]+stateID.pseudoCov[-1]+stateID.terminal_states))
	out = ''.join(f'X{j}(G,v,critTau,tau0,tau1,VI,DR)+' for j in x)
	file.write(f'\t\t\t\tc{len(stateID.covIntervals)} = {out[:-1]}\n')
	file.write(f'\t\t\tout[i] = c{len(stateID.covIntervals)}\n')
	file.write('\treturn out')
