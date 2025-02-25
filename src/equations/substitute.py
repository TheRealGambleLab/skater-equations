### SKaTER State Function Subs
# A module with functions to generate the functions for SKaTER calculations

import numpy as np
from copy import deepcopy

def p_sub(path:list[int],Vmat:np.ndarray,delta:str) -> str:
	if len(path) == 0: 
		return '1'
	elif len(path) == 1: 
		#return f'p{path[0]}'
		return f'exp(-VI[{path[0]}]*{delta})'
	elif len(path) == 2: 
		return f'(v[{Vmat[path[0],path[1]]}]/(VI[{path[0]}]-VI[{path[1]}]))*({p_sub(path[1:],Vmat,delta)}-{p_sub(path[:1],Vmat,delta)})'
	else:
		return f'(v[{Vmat[path[0],path[1]]}]/(VI[{path[0]}]-VI[{path[1]}]))*({p_sub(path[1:],Vmat,delta)}-{q_sub(path[0],path[1:],Vmat,delta)})'

def q_sub(base:int,path:list[int],Vmat:np.ndarray,delta:str) -> str:
	if len(path) < 2: 
		raise Exception('Invalid')
	elif len(path) == 2:
		return f'(v[{Vmat[path[0],path[1]]}]/(VI[{base}]-VI[{path[1]}]))*({p_sub(path[1:],Vmat,delta)}-{p_sub([base],Vmat,delta)})'
	else:
		return f'(v[{Vmat[path[0],path[1]]}]/(VI[{base}]-VI[{path[1]}]))*({p_sub(path[1:],Vmat,delta)}-{q_sub(base,path[1:],Vmat,delta)})'

def probSub(probList:list[int],Veye:list[list[int]],Vmat:np.ndarray,delta:int,pseudoEnter:bool = False,pseudoExit:bool = False):
	"""probSub takes the probabilities from a list of probability connections and converts it into a mathematical string"""
	if pseudoEnter:
		delta_str = '(tau-critTau['+str(delta)+'])'
	elif pseudoExit:
		delta_str = '(critTau['+str(delta)+']-tau)'
	else:
		delta_str = 'd['+str(delta)+']'
	probString = p_sub(probList,Vmat,delta_str)
	return probString

def cSub(jumpList):
	"""cSub performs substitutions for the constant C in funSub 
	localV is imported as jumpList"""
	assert isinstance(jumpList,list) # Check to make sure jumpList is a list
	#zeroError = []
	if len(jumpList) == 0: # C0
		return 'G*(vn-v[0])'
	
	output = 'G*vn'
	temp = ''
	# Divide by all states
	for i in jumpList:
		temp += 'VI[' + str(i) + ']*'
		#zeroError.append('VI['+str(i)+']')
	output += '/('+temp[:-1]+')'

	# Subtract all previous states, starting with vb
	output += '-('+cSub([]) + ')/('
	temp = ''
	for i in jumpList:
		temp += '(VI[' + str(i) +']-v[0])*'
		#zeroError.append('VI['+str(i)+']-vb')
	output += temp[:-1] + ')'
	for i in range(1,len(jumpList)):
		temp = '('+cSub(jumpList[:i]) +')'
		temp2 = '/('
		for j in jumpList[i:]:
			temp2 +='(VI['+str(j)+']-VI['+str(jumpList[i-1])+'])*'
			#zeroError.append('VI['+str(j)+']-VI['+str(jumpList[i-1])+']')
		temp += temp2[:-1] + ')'
		output += '-'+ temp
	# Return solution
	return output

def funSub(funComp,tau2crit,pseudo=False):
	"""funSub takes the integrated components of stateFun and converts it into a mathemtatical string"""
	zeroError = []
	checks = []
	if pseudo:
		conversion = deepcopy(funComp.convertVI)
		localV = [conversion[i] for i in funComp.v]
	else:
		localV = deepcopy(funComp.v)
	# Split by type of funComp
	if not funComp.conn[2]: #dy = f(x)
		# Add first part of equation
		if funComp.pseudoCheck:
			checks.append('chkT = int(t>tau)')
			compString = 'chkT*(G*vn*(t-tau)'
		else:
			checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
			compString = 'chk'+ str(tau2crit[funComp.tau])+'*(G*vn*(t-critTau[' + str(tau2crit[funComp.tau])+'])'

		# Solve direct integration of dr(t) separately
		if len(localV) == 1:
			if funComp.pseudoCheck:
				checks.append('chkT = int(t>tau)')
				compString += '-((' + cSub([]) + ')/v[0])*(1-exp(-v[0]*chkT*(t-tau))))'
			else:
				checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
				compString += '-((' + cSub([]) + ')/v[0])*(1-exp(-v[0]*chk'+str(tau2crit[funComp.tau])+'*(t-critTau[' + str(tau2crit[funComp.tau]) +']))))'
			#zeroError.append('vb')
			return compString,zeroError,checks
		else:
			temp = ''
			for i in localV[:-1]:
				temp += 'VI[' + str(i) +']*'
				#zeroError.append('VI['+str(i)+']')
			compString += '/(' + temp[:-1] + ')'
		# Solve all other States
		# Subtract DRB release term
		compString += '-(('+cSub([])+')'
		temp = '/(v[0]*'
		#zeroError.append('vb')
		for i in localV[:-1]:
			temp += '(VI[' + str(i) + ']-v[0])*'
			zeroError.append('VI['+str(i)+']-v[0]')
		
		if funComp.pseudoCheck:
			checks.append('chkT = int(t>tau)')
			compString += temp[:-1] + '))*(1-exp(-v[0]*chkT*(t-tau)))'
		else:
			checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
			compString += temp[:-1] + '))*(1-exp(-v[0]*chk'+str(tau2crit[funComp.tau])+'*(t-critTau['+str(tau2crit[funComp.tau])+'])))'

		# Subtract second part of equation
		for i in range(1,len(localV)-1):
			temp = '(('+cSub(localV[:i]) + ')'
			temp2 = '/(VI['+str(localV[i-1])+']*'
			#zeroError.append('VI['+str(localV[i-1])+']')
			for j in localV[i:-1]:
				temp2 += '(VI['+str(j)+']-VI['+str(localV[i-1])+'])*'
				zeroError.append('VI['+str(j)+']-VI['+str(localV[i-1])+']')
			
			if funComp.pseudoCheck:
				checks.append('chkT = int(t>tau)')
				temp += temp2[:-1] + '))*(1-exp(-VI['+str(localV[i-1])+']*chkT*(t-tau)))'
			else:
				checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
				temp += temp2[:-1] + '))*(1-exp(-VI['+str(localV[i-1])+']*chk'+str(tau2crit[funComp.tau])+'*(t-critTau['+str(tau2crit[funComp.tau])+'])))'
			
			compString += '-'+ temp
		
		# Subtract third part of equation
		if funComp.pseudoCheck:
			checks.append('chkT = int(t>tau)')
			compString += '-((' + cSub(localV[:-1]) +')/VI['+str(localV[-2])+'])*(1-exp(-VI['+str(localV[-2])+']*chkT*(t-tau))))'
			#zeroError.append('VI['+str(localV[-2])+']')
		else:
			checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
			compString += '-((' + cSub(localV[:-1]) +')/VI['+str(localV[-2])+'])*(1-exp(-VI['+str(localV[-2])+']*chk'+str(tau2crit[funComp.tau])+'*(t-critTau['+str(tau2crit[funComp.tau])+']))))'
			#zeroError.append('VI['+str(localV[-2])+']')

	else:
		assert funComp.conn[2]
		# Add first part of equation
		if funComp.pseudoCheck:
			checks.append('chkT = int(t>tau)')
			compString = 'chkT*(G*vn'
		else:
			checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
			compString = 'chk'+str(tau2crit[funComp.tau])+'*(G*vn'
		temp = ''
		for i in localV:
			temp += 'VI[' + str(i) +']*'
			#zeroError.append('VI['+str(i)+']')
		compString += '/(' + temp[:-1] + ')'

		# Subtract DRB release term
		compString += '-(('+cSub([])+')'
		temp = '/('
		for i in localV:
			temp += '(VI[' + str(i) + ']-v[0])*'
			zeroError.append('VI['+str(i)+']-v[0]')
		
		if funComp.pseudoCheck:
			checks.append('chkT = int(t>tau)')
			compString += temp[:-1] + '))*exp(-v[0]*chkT*(t-tau))'
		else:
			checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
			compString += temp[:-1] + '))*exp(-v[0]*chk'+str(tau2crit[funComp.tau])+'*(t-critTau['+str(tau2crit[funComp.tau])+']))'

		# Subtract second part of equation
		for i in range(1,len(localV)):
			temp = '(('+cSub(localV[:i]) + ')'
			temp2 = '/('
			for j in localV[i:]:
				temp2 += '(VI['+str(j)+']-VI['+str(localV[i-1])+'])*'
				zeroError.append('VI['+str(j)+']-VI['+str(localV[i-1])+']')
			
			if funComp.pseudoCheck:
				checks.append('chkT = int(t>tau)')
				temp += temp2[:-1] + '))*exp(-VI['+str(localV[i-1])+']*chkT*(t-tau))'
			else:
				checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
				temp += temp2[:-1] + '))*exp(-VI['+str(localV[i-1])+']*chk'+str(tau2crit[funComp.tau])+'*(t-critTau['+str(tau2crit[funComp.tau])+']))'
			compString += '-'+ temp
		
		# Subtract third part of equation
		if funComp.pseudoCheck:
			checks.append('chkT = int(t>tau)')
			compString += '-(' + cSub(localV) +')*exp(-VI['+str(localV[-1])+']*chkT*(t-tau)))'
		else:
			checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
			compString += '-(' + cSub(localV) +')*exp(-VI['+str(localV[-1])+']*chk'+str(tau2crit[funComp.tau])+'*(t-critTau['+str(tau2crit[funComp.tau])+'])))'
	checks = [*set(checks)]
	checks.sort()
	# Output final result
	return (compString,zeroError,checks)

def cSubSteadyState(jumpList,forM=False):
	"""cSub performs substitutions for the constant C in funSub 
	localV is imported as jumpList"""
	if forM: output = '1'
	else: output = 'G*vn'

	if len(jumpList) == 0: return output #C0
	
	temp = ''
	# Divide by all states
	for i in jumpList:
		temp += 'VI[' + str(i) + ']*'
	output += '/('+temp[:-1]+')'
	
	# Subtract all states
	for i in range(1,len(jumpList)):
		temp = '('+cSubSteadyState(jumpList[:i],forM) +')'
		temp2 = '/('
		for j in jumpList[i:]:
			temp2 +='(VI['+str(j)+']-VI['+str(jumpList[i-1])+'])*'
		temp += temp2[:-1] + ')'
		output += '-'+ temp
	# Return solution
	return output


def funSubSteadyState(funComp,tau2crit,pseudo=False,forM = False):
	""" A function to calculate steady state """
	zeroError=[]
	if pseudo:
		localV = [funComp.convertVI[i] for i in funComp.v]
	else:
		localV = deepcopy(funComp.v)
	if forM:
		base = '1'
	else:
		base = 'G*vn'

	if (not funComp.conn[2]) and (funComp.conn[1] or funComp.conn[0]): #dy = f(x)
		# there are exits/entrances by extension
		# Add first part of equation
		if funComp.pseudoCheck: #entering
			compString = '(('+base+'*(critTau[' + str(tau2crit[funComp.tau])+']-tau))'
		#elif pseudo: #exiting
		#	compString = '((G*vn*(tau-critTau' + str(funComp.tau-1)+'))'
		else:
			compString = '(('+base+'*d[' + str(funComp.tau+1)+'])'

		# Solve direct integration of dr(t) separately
		if len(localV) == 1:
			return compString + ')',zeroError
		else:
			temp = ''
			for i in localV[:-1]:
				temp += 'VI[' + str(i) +']*'
				#zeroError.append('VI['+str(i)+']')
			compString += '/(' + temp[:-1] + ')'
		# Solve all other States
		# Subtract second part of equation
		for i in range(1,len(localV)-1):
			temp = '(('+cSubSteadyState(localV[:i],forM) + ')'
			temp2 = '/(VI['+str(localV[i-1])+']*'
			#zeroError.append('VI['+str(localV[i-1])+']')
			for j in localV[i:-1]:
				temp2 += '(VI['+str(j)+']-VI['+str(localV[i-1])+'])*'
				zeroError.append('VI['+str(j)+']-VI['+str(localV[i-1])+']')
			if funComp.pseudoCheck:
				temp += temp2[:-1] + '))*(1-exp(-VI['+str(localV[i-1])+']*(critTau['+str(tau2crit[funComp.tau])+']-tau)))'
			#elif pseudo:
			#	temp += temp2[:-1] + '))*(1-exp(-VI'+str(localV[i-1])+'*(tau-critTau'+str(funComp.tau-1)+')))'
			else:
				temp += temp2[:-1] + '))*(1-exp(-VI['+str(localV[i-1])+']*d['+str(funComp.tau+1)+']))'
			compString += '-'+ temp
		
		# Subtract third part of equation
		if funComp.pseudoCheck:
			compString += '-((' + cSubSteadyState(localV[:-1],forM) +')/VI['+str(localV[-2])+'])*(1-exp(-VI['+str(localV[-2])+']*(critTau['+str(tau2crit[funComp.tau])+']-tau))))'
		#elif pseudo:
		#	compString += '-((' + cSubSteadyState(localV[:-1]) +')/VI'+str(localV[-2])+')*(1-exp(-VI'+str(localV[-2])+'*(tau-critTau'+str(funComp.tau-1)+'))))'
		else:
			compString += '-((' + cSubSteadyState(localV[:-1],forM) +')/VI['+str(localV[-2])+'])*(1-exp(-VI['+str(localV[-2])+']*d['+str(funComp.tau+1)+'])))'
		#zeroError.append('VI['+str(localV[-2])+']')

	elif funComp.conn[1]: # there are exiting states by extension
		assert funComp.conn[2] #dy = -vy + f(x) (should have already caught all states)
		compString = '('+base+'/('
		temp = ''
		for i in localV:
			temp += 'VI['+str(i) + ']*'
			#zeroError.append('VI['+str(i) + ']')
		compString += temp[:-1]+')'

		# Subtract second part of equation
		for i in range(1,len(localV)):
			temp = '(('+cSubSteadyState(localV[:i],forM) + ')'
			temp2 = '/('
			for j in localV[i:]:
				temp2 += '(VI['+str(j)+']-VI['+str(localV[i-1])+'])*'
				zeroError.append('VI['+str(j)+']-VI['+str(localV[i-1])+']')
			if funComp.pseudoCheck:
				temp += temp2[:-1] + '))*exp(-VI['+str(localV[i-1])+']*(critTau['+str(tau2crit[funComp.tau])+']-tau))'
			#elif pseudo:
			#	temp += temp2[:-1] + '))*exp(-VI'+str(localV[i-1])+'*(tau-critTau'+str(funComp.tau-1)+'))'
			else:
				temp += temp2[:-1] + '))*exp(-VI['+str(localV[i-1])+']*d['+str(funComp.tau+1)+'])'
			compString += '-'+ temp
		
		# Subtract third part of equation
		if funComp.pseudoCheck:
			compString += '-(' + cSubSteadyState(localV,forM) +')*exp(-VI['+str(localV[-1])+']*(critTau['+str(tau2crit[funComp.tau])+']-tau)))'
		#elif pseudo:
		#	compString += '-(' + cSubSteadyState(localV) +')*exp(-VI'+str(localV[-1])+'*(tau-critTau'+str(funComp.tau-1)+')))'
		else:
			compString += '-(' + cSubSteadyState(localV,forM) +')*exp(-VI['+str(localV[-1])+']*d['+str(funComp.tau+1)+']))'

	elif funComp.conn[0]:
		assert not funComp.conn[1] #already removed states with extension
		assert funComp.conn[2] #dy = -vy + f(x)
		compString = '('+base+'/('
		temp = ''
		for i in localV:
			temp += 'VI['+str(i) + ']*'
			#zeroError.append('VI['+str(i)+']')
		compString += temp[:-1]+'))'

	elif funComp.conn[2] and not (funComp.conn[0] or funComp.conn[1]):
		# mRNA with remaining splicing events
		compString = '('+base+'/('
		temp = ''
		for i in localV:
			temp += 'VI['+str(i) + ']*'
			#zeroError.append('VI['+str(i)+']')
		compString += temp[:-1]+'))'

	else:
		# mature mRNA
		assert not (funComp.conn[0] or funComp.conn[1] or funComp.conn[2])
		compString = '0'

	return compString,zeroError