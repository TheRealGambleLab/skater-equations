### SKaTER State Assemble ###
# Assembles the solutions to SKaTER state equations

import numpy as np
from pathlib import Path

from .parse import StateID
from .assemble import JumpProb, simplify


def cSub(jumpList,forM=False):
	"""cSub performs substitutions for the constant C in funSub 
	localV is imported as jumpList"""
	output = 'G'

	if len(jumpList) == 0: return output #C0
	
	temp = ''
	# Divide by all states
	for i in jumpList:
		temp += f'VI[{i}]*'
	output += f'/({temp[:-1]})'
	
	# Subtract all states
	for i in range(1,len(jumpList)):
		temp = f'({cSub(jumpList[:i],forM)})'
		temp2 = '/('
		for j in jumpList[i:]:
			temp2 +=f'(VI[{j}]-VI[{jumpList[i-1]}])*'
		temp += temp2[:-1] + ')'
		output += '-'+ temp
	# Return solution
	return output

def probSub(probList,Veye,Vmat,delta,pseudoEnter = False,pseudoExit = False):
	"""probSub takes the probabilities from a list of probability connections and converts it into a mathematical string"""
	# Check length of probList
	if len(probList) == 0:
		# No length->no lambda exits->what entered must leave
		return '1'
	if len(probList) == 1: #only 1 term
		# This means P is holding the probability of not leaving the current state
		# P = exp(-1*delta*sum(Veye))
		if pseudoEnter:
			probString = f'exp(-(tau_0-critTau[{delta}])*('
		elif pseudoExit:
			probString = 'exp(-(tau_1-tau_0)*('
		else:
			probString = f'exp(-d[{delta}]*('
		# get lambda from Veye
		temp = ''
		for i in Veye[probList[0]]: #already checked that probList has only 1 element
			temp += f'v[{i-1}]+'
		probString += temp[:-1] + '))'
		return probString
	
	# Check for mutually exclusive paths
	if len(set(Veye[probList[-2]]) - set(Veye[probList[-1]]))> 1:
		probString = f'(v[{Vmat[probList[-2],probList[-1]]-1}]/('
		temp = ''
		for i in set(Veye[probList[-2]]) - set(Veye[probList[-1]]):
			temp += f'v[{i-1}]+'
		probString += temp[:-1] + '))*'
	else:
		probString = ''
	
	# Add term for all events that occured (or mutually exclusive) during d
	if pseudoEnter:
		probString += f'((1-exp(-(tau_0-critTau[{delta}])*('
	elif pseudoExit:
		probString += '((1-exp(-(tau_1-tau_0)*('
	else:
		probString += f'((1-exp(-d[{delta}]*('
	temp = ''
	for i in set(Veye[probList[0]]) - set(Veye[probList[-1]]):
		temp += f'v[{i-1}]+'
	probString += temp[:-1] +')))'
	
	# Add term for independent events that did not occur
	if len(Veye[probList[-1]]) > 0: 
		# only need to add term if there are more terms remaining in Veye
		if pseudoEnter:
			probString += f'*exp(-(tau_0-critTau[{delta}])*('
		elif pseudoExit:
			probString += '*exp(-(tau_1-tau)*('
		else:
			probString += f'*exp(-d[{delta}]*('
		temp = ''
		for i in Veye[probList[-1]]:
			temp += f'v[{i-1}]+'
		probString += temp[:-1] + '))'
	
	# If probList is a single lambda event, we do not need to account for paths
	if len(probList) == 2:
		probString += ')'
		return probString
	
	# Otherwise, need to multiply by weight of taking this particular path
	temp = ''
	for i in range(len(probList)-1):
		# Add term to avoid unecessary fractions:
		if len(set(Veye[probList[i]]) - set(Veye[probList[-1]])-set([Vmat[probList[i],probList[i+1]]])) == 0:
			continue # Vmat was the only term to leave, so would be *(vi/vi)
		temp += f'*(v[{Vmat[probList[i],probList[i+1]]-1}]/('
		temp2 = ''
		for j in set(Veye[probList[i]]) - set(Veye[probList[-1]]):
			temp2 +=f'v[{j-1}]+'
		temp += temp2[:-1] + '))'
	probString += temp

	# Now, Subtract component probabilities
	temp = ''
	for i in range(2,len(probList)):
		# Loop through all paths
		temp = '-' + probSub(probList[:i],Veye,Vmat,delta,pseudoEnter,pseudoExit)
		# Multiply by fraction of that path that would have ended up in this state
		if i == len(probList)-1:
			# This is to avoid a 0/0 term
			break
		temp2 = ''
		for j in range(i,len(probList)-1):
			temp2 += f'(v[{Vmat[probList[j-1],probList[j]]-1}]/('
			temp3 = ''
			for k in set(Veye[probList[j]])-set(Veye[probList[-1]]): #Check this line
				temp3 += f'v[{k-1}]+'
			temp2 += temp3[:-1] + '))*'
		temp = temp2[:-1]
	probString += temp + ')'
	return probString

def drSub(stateID:StateID,stateProb:list[list[int]]):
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
	forM = False

	if len(veye[path[-1]]) == 0 and state_tau[path[-1]]>=0 : #dy = f(x)
		# there are exits/entrances by extension but no splicing events
		# Add first part of equation
		compString = '((G*(tau_1-tau_0))'

		# Solve direct integration of dr(t) separately
		if len(path) == 1:
			return compString + ')',zeroError
		else:
			temp = ''
			for i in path[:-1]:
				temp += f'VI[{i}]*'
				#zeroError.append('VI['+str(i)+']')
			compString += f'/({temp[:-1]})'
		# Solve all other States
		# Subtract second part of equation
		for i in range(1,len(path)-1):
			temp = f'(({cSub(path[:i],forM)})'
			temp2 = f'/(VI[{path[i-1]}]*'
			#zeroError.append('VI['+str(localV[i-1])+']')
			for j in path[i:-1]:
				temp2 += f'(VI[{j}]-VI[{path[i-1]}])*'
				zeroError.append(f'VI[{j}]-VI[{path[i-1]}]')
			temp += f'{temp2[:-1]}))*(1-exp(-VI[{path[i-1]}]*(tau_1-tau_0)))'
			compString += '-'+ temp
		
		# Subtract third part of equation
		compString += f'-(({cSub(path[:-1],forM)})/VI[{path[-2]}])*(1-exp(-VI[{path[-2]}]*(tau_1-tau_0))))'
	elif len(veye[path[-1]]) > 0:# and state_tau[path[-1]] >= 0 : # dy = -vy + f(x)
		compString = '(G/('
		temp = ''
		for i in path:
			temp += f'VI[{i}]*'
			#zeroError.append('VI['+str(i) + ']')
		compString += temp[:-1]+')'

		# Subtract second part of equation
		for i in range(1,len(path)):
			temp = f'(({cSub(path[:i],forM)})'
			temp2 = '/('
			for j in path[i:]:
				temp2 += f'(VI[{j}]-VI[{path[i-1]}])*'
				zeroError.append(f'VI[{j}]-VI[{path[i-1]}]')
			temp += f'{temp2[:-1]}))*exp(-VI[{path[i-1]}]*(tau_1-tau_0))'
			compString += '-'+ temp
		
		# Subtract third part of equation
		compString += f'-({cSub(path,forM)})*exp(-VI[{path[-1]}]*(tau_1-tau_0)))'
	else:
		assert False

	return compString,zeroError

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
		funString = f'{pseudo_list[i]}*{temp[0]} + '
		zeroError.extend(temp[1])
		stateFun[i]['ops'].append(f'tau_0 = max(tau0,critTau[{stateID.tau2crit[state_tau[i]]}])')
		stateFun[i]['ops'].append(f'tau_1 = max(tau1,critTau[{stateID.tau2crit[state_tau[i]]}])')
		try:
			stateFun[i]['ops'].append(f'tau_1 = min(tau_1,critTau[{stateID.tau2crit[state_tau[i]+1]}])')
		except:
			pass
		# Add probability of entering state by a jump
		for x in stateProb[i]:
			coefs = '*'
			for j in range(1,len(x)):
				coefs += f'v[{int(stateID.Vmat[x[j-1],x[j]])-1}]*'
			temp = funcSub(x,stateID.Veye,state_tau)
			funString += pseudo_list[x[0]]+coefs+temp[0]+' + '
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
	file.write('def calculateDR(v,critTau):\n')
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
		file.write('\n'+tag)
		file.write(f'def {j}(pos,tau,critN,G,v,VI,DR,offset,label):\n')
		file.write('\tcritTau = tau[critN]\n')
		file.write('\tout = np.zeros(len(pos))\n')
		for i in range(len(stateID.covIntervals)+1):
			file.write(f'\tt{i} = np.nan\n\tc{i} = np.nan\n')
		file.write('\tfor i,n in enumerate(pos):\n')
		file.write('\t\tif n < critN[0]:\n\t\t\tout[i] = np.nan\n')
		for i,y in enumerate(jctrep[:-1]):
			file.write(f'\t\telif n < critN[{i+1}]:\n')
			if len(y[0]+y[1]+y[2]) == 0: file.write(f'\t\t\tout[i] = np.nan\n')
			else:
				file.write(f'\t\t\tif t{i} != tau[n]:\n')
				file.write(f'\t\t\t\tt{i} = tau[n]\n')
				file.write(f'\t\t\t\ttau0 = t{i}+offset\n\t\t\t\ttau1 = t{i}+offset+label\n')
				unspliced = ''.join(f'X{x}(G,v,critTau,tau0,tau1,VI,DR)+' for x in y[0]+y[1])
				file.write(f'\t\t\t\tunspliced = {unspliced[:-1]}\n')
				spliced = ''.join(f'X{x}(G,v,critTau,tau0,tau1,VI,DR)+' for x in y[2])
				file.write(f'\t\t\t\tspliced = {spliced[:-1]}\n')
				file.write(f'\t\t\t\ttotal = spliced + unspliced\n')
				file.write(f'\t\t\t\tif total == 0: c{i} = np.nan\n')
				file.write(f'\t\t\t\telse: c{i} = spliced/total\n')
				file.write(f'\t\t\tout[i] = c{i}\n')
		y = jctrep[-1]
		i = len(stateID.covIntervals)
		file.write(f'\t\telse:\n')
		if len(y[0]+y[1]+y[2]) == 0: file.write(f'\t\t\t\tout[i] = np.nan\n')
		else:
			file.write(f'\t\t\tif t{i} != tau[n]:\n')
			file.write(f'\t\t\t\tt{i} = tau[n]\n')
			file.write(f'\t\t\t\ttau0 = t{i}+offset\n\t\t\t\ttau1 = t{i}+offset+label\n')
			unspliced = ''.join(f'X{x}(G,v,critTau,tau0,tau1,VI,DR)+' for x in y[0]+y[1])
			file.write(f'\t\t\t\tunspliced = {unspliced[:-1]}\n')
			spliced = ''.join(f'X{x}(G,v,critTau,tau0,tau1,VI,DR)+' for x in y[2])
			file.write(f'\t\t\t\tspliced = {spliced[:-1]}\n')
			file.write(f'\t\t\t\ttotal = spliced + unspliced\n')
			file.write(f'\t\t\t\tif total == 0: c{i} = np.nan\n')
			file.write(f'\t\t\t\telse: c{i} = spliced/total\n')
			file.write(f'\t\t\tout[i] = c{i}\n')
		file.write('\treturn out\n')

	# Write coverage
	file.write('\n'+tag)
	file.write('def coverage(pos,tau,critN,G,v,VI,DR,offset,label):\n')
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
		file.write(f'\t\t\t\ttau0 = t{i}+offset\n\t\t\t\ttau1 = t{i}+offset+label\n')
		x = list(set(stateID.nascentAddCov[i]+stateID.intermediateAddCov[i]+stateID.matureAddCov[i]+stateID.pseudoCov[i]))
		out = ''.join(f'X{j}(G,v,critTau,tau0,tau1,VI,DR)+' for j in x)
		file.write(f'\t\t\t\tc{i} = {out[:-1]}\n')
		file.write(f'\t\t\tout[i] = c{i}\n')
	
	file.write('\t\telse:\n')
	file.write(f'\t\t\tif t{len(stateID.covIntervals)} != tau[n]:\n')
	file.write(f'\t\t\t\tt{len(stateID.covIntervals)} = tau[n]\n')
	file.write(f'\t\t\t\ttau0 = t{len(stateID.covIntervals)}+offset\n\t\t\t\ttau1 = t{len(stateID.covIntervals)}+offset+label\n')
	x = list(set(stateID.nascentAddCov[-1]+stateID.intermediateAddCov[-1]+stateID.matureAddCov[-1]+stateID.pseudoCov[-1]+stateID.terminal_states))
	out = ''.join(f'X{j}(G,v,critTau,tau0,tau1,VI,DR)+' for j in x)
	file.write(f'\t\t\t\tc{len(stateID.covIntervals)} = {out[:-1]}\n')
	file.write(f'\t\t\tout[i] = c{len(stateID.covIntervals)}\n')
	file.write('\treturn out')
