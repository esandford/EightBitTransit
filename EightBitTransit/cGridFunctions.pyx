# cython: profile=True, language_level=3
from __future__ import division
import numpy as np
import copy
from scipy import stats
from imageio import imread
from libc.math cimport sqrt, asin

__all__ = ['positions', 'pixelate_image', 'lowres_grid', 'pixeloverlaparea', 'LDfluxsmall']

def positions(n, m, t, tref, v):
	"""
	Calculates the (x,y) position of the n x m pixel grid at each time t.
	
	Inputs:
	n = height of grid, in pixels
	m = width of grid, in pixels
	t = array of times at which to output pixel grid positions
	tref = reference transit midpoint time [time units]
	v = grid velocity [1/(time units)] (since distance is in units of R*)
	
	Outputs:
	pos = array of shape (len(t), n, m, 2) containing thepositions of pixel (n,m) at each time t. pos[k,:,:,0] are
		the x-positions of the whole grid at time t=k; pos[k,:,:,1] are the y-positions.
	"""
	pos = np.zeros((len(t),n,m,2),dtype=float)
	w = (2./n)
	
	#y positions are constant in time
	#y = np.zeros(n)
	for i in range(1,n+1):
		#y[i] = 1. - (w/2.) - (i-1.)*w
		pos[:,i-1,:,1] = 1. - (w/2.) - (i-1.)*w
		
	#x positions are time-evolving
	jmid = 1. + (m-1.)/2.
	xmidref = 0. #x position of reference pixel at tref
	
	xref = np.zeros(m,dtype=float)
	#at time t=tref:
	for j in range(1,m+1):
		xref[j-1] = xmidref + (j-jmid)*w
	
	#pixels shift linearly in time
	for k in range(0,len(t)):
		for j in range(1,m+1):
			pos[k,:,j-1,0] = xref[j-1] + (t[k] - tref)*v
	
	if v != 0.:
		#tMin = tref - (2. + w*(m-1))/(2.*v)
		#tMax = tref + (2. + w*(m-1))/(2.*v)
		tMin = tref - (2. + w*m)/(2.*np.abs(v))
		tMax = tref + (2. + w*m)/(2.*np.abs(v))
	
		overlappingTimesMask = (t > tMin) & (t < tMax)
	else:
		overlappingTimesMask = np.ones_like(t).astype(bool)
	
	#print(overlappingTimesMask)	
	overlappingTimes = t[overlappingTimesMask]
	overlappingPos = pos[overlappingTimesMask]
	#print(overlappingTimes)
	#print(overlappingPos)
	return overlappingPos, overlappingTimes

def pixelate_image(imfile, nside, method='mode', rounding=False):
	"""
	Inputs:
	imfile = image file
	nside = None or number of desired pixels per side (generates a square grid)
	#imgrid = (N, M, 3) RGB matrix describing image
	
	Outputs:
	if nside = None:
		tau = (N, M) matrix of opacities, where each entry is either 0 (transparent) or 1 (opaque)
	else:
		tau = (nside, (M*nside)/N) matrix of opacities, where each entry is either 0 (transparent) or 1 (opaque)
	"""
	
	imgrid = imread(imfile)
	imgrid = imgrid[:,:,0:3]
	if nside is None:
		#print np.shape(imgrid[:,:,0])
		tau = np.ones_like(imgrid[:,:,0]) - (np.sqrt((np.sum((imgrid/256.)**2,axis=2))/3.))
		#return tau
	else:
		imshape = np.shape(imgrid[:,:,0])
		#print imshape
		diff = np.abs(imshape[0] - imshape[1])
		side1 = diff//2
		side2 = diff - side1
		
		if imshape[0] > imshape[1]: #height > width
			side1 = np.ones((imshape[0], side1, 3))*255
			side2 = np.ones((imshape[0], side2, 3))*255
			imgrid = np.hstack((side1,imgrid,side2))
		
		#else: #width > height
			#side1 = np.ones((side1, imshape[1], 3))*255
			#side2 = np.ones((side2, imshape[1], 3))*255
			#imgrid = np.vstack((side1,imgrid,side2))
		
		imshape = np.shape(imgrid[:,:,0])
		
		mside = int(np.round((imshape[1]*nside)/float(imshape[0])))
		
		tau_orig = np.ones_like(imgrid[:,:,0]) - (np.sqrt((np.sum((imgrid/256.)**2,axis=2))/3.))
		tau_orig_pos = positions(n=imshape[0],m=imshape[1],t=np.atleast_1d(np.array((0))),tref=0,v=0.)[0][0]

		w = 2./imshape[0]
		
		tau = np.zeros((nside,mside))

		newpix_height = float(imshape[0]*w)/float(nside)
		newpix_width = float(imshape[1]*w)/float(mside)
		
		for (i,j), value in np.ndenumerate(tau):
			topedge = (tau_orig_pos[0,0,1] + w/2.) - i*newpix_height
			bottomedge = (tau_orig_pos[0,0,1] + w/2.) - (i+1)*newpix_height
			
			leftedge = (tau_orig_pos[0,0,0] - w/2.) + j*newpix_width
			rightedge = (tau_orig_pos[0,0,0] - w/2.) + (j+1)*newpix_width
			
			thisneighborhoodmask = ((tau_orig_pos[:,:,0] > leftedge) & (tau_orig_pos[:,:,0] < rightedge) & (tau_orig_pos[:,:,1] > bottomedge) & (tau_orig_pos[:,:,1] < topedge))
			
			if method=='mode':
				tau[i,j] = np.round(np.ravel(stats.mode(tau_orig[thisneighborhoodmask],axis=None)[0])[0])
			elif method=='mean':
				if rounding==True:
					tau[i,j] = np.round(np.mean(tau_orig[thisneighborhoodmask]))
				else:
					tau[i,j] = np.mean(tau_orig[thisneighborhoodmask])

	tau[tau <= 0.004] = 0.
	return tau

def lowres_grid(opacitymat, positions, nside, method='mean', rounding=False):
	"""
	Inputs:
	opacitymat = matrix of 0 = transparent, 1 = opaque
	nside = None or number of desired pixels per side (generates a square grid)
	method = 'mode' or 'mean'
	rounding = if method is mean, round each big pixel opacity to 0 or 1. otherwise, allow for continuous opacities between 0 and 1.
	
	Outputs:
	lowres_tau = (nside, (M*nside)/N) matrix of opacities, where each entry is either 0 (transparent) or 1 (opaque)
	"""
	
	imshape = np.shape(opacitymat)
	
	diff = np.abs(imshape[0] - imshape[1])
	side1 = diff//2
	side2 = diff - side1
	
	if imshape[0] > imshape[1]: #height > width
		side1 = np.zeros((imshape[0], side1))
		side2 = np.zeros((imshape[0], side2))
		opacitymat = np.hstack((side1,opacitymat,side2))
	
	imshape = np.shape(opacitymat)
	
	mside = int(np.round((imshape[1]*nside)/float(imshape[0])))
	
	tau_orig_pos = positions[0]
	
	w = 2./imshape[0]
	
	lowres_tau = np.zeros((nside,mside))
	
	newpix_height = float(imshape[0]*w)/float(nside)
	newpix_width = float(imshape[1]*w)/float(mside)
	
	for (i,j), value in np.ndenumerate(lowres_tau):
		topedge = (tau_orig_pos[0,0,1] + w/2.) - i*newpix_height
		bottomedge = (tau_orig_pos[0,0,1] + w/2.) - (i+1)*newpix_height
		
		leftedge = (tau_orig_pos[0,0,0] - w/2.) + j*newpix_width
		rightedge = (tau_orig_pos[0,0,0] - w/2.) + (j+1)*newpix_width
		
		thisneighborhoodmask = ((tau_orig_pos[:,:,0] > leftedge) & (tau_orig_pos[:,:,0] < rightedge) & (tau_orig_pos[:,:,1] > bottomedge) & (tau_orig_pos[:,:,1] < topedge))
		
		if method=='mode':
			lowres_tau[i,j] = np.round(np.ravel(stats.mode(opacitymat[thisneighborhoodmask],axis=None)[0])[0])
		elif method=='mean':
			if rounding==True:
				lowres_tau[i,j] = np.round(np.mean(opacitymat[thisneighborhoodmask]))
			else:
				lowres_tau[i,j] = np.mean(opacitymat[thisneighborhoodmask])
		
	return lowres_tau

cdef double circle_integral(double x):
	"""
	Integral of sqrt(1 - x**2), i.e. of the upper half of the unit circle, for -1 <= x <= 1.
	"""
	return 0.5*(x*sqrt((1. - x)*(1. + x)) + asin(x))

cpdef double pixeloverlaparea(double x0, double y0, double w):
	"""
	Calculates the area of overlap of a square pixel at centered at (x0, y0) of width w with the stellar disk.
	
	Inputs:
	x0 = x-coordinate of pixel center
	y0 = y-coordinate of pixel center
	w = pixel width
	
	Outputs:
	norm_area = exact area of overlap between pixel and stellar disk, normalized by the area of the stellar disk
	"""
	cdef:
		double left, right, bottom, top, a, b, mid, limb, upper, lower, area, tmp, pi=3.141592653589793
		double edges[6]
		double ys[2]
		int i, j, n
	
	#part of the pixel's x-range that overlaps the stellar disk
	left = max(x0 - 0.5*w, -1.)
	right = min(x0 + 0.5*w, 1.)
	bottom = y0 - 0.5*w
	top = y0 + 0.5*w
	
	if left >= right or bottom >= 1. or top <= -1.:
		return 0.
	
	#split the x-range where the stellar limb crosses the top or bottom side of the pixel. Between two consecutive
	# edges, the overlap region is bounded above by either the pixel or the limb, and likewise below.
	edges[0] = left
	edges[1] = right
	n = 2
	ys[0] = bottom
	ys[1] = top
	for i in range(0,2):
		if -1. < ys[i] < 1.:
			limb = sqrt((1. - ys[i])*(1. + ys[i]))
			if left < -limb < right:
				edges[n] = -limb
				n += 1
			if limb > 0. and left < limb < right:
				edges[n] = limb
				n += 1
	
	#sort the edges
	for i in range(1,n):
		j = i
		while j > 0 and edges[j-1] > edges[j]:
			tmp = edges[j-1]
			edges[j-1] = edges[j]
			edges[j] = tmp
			j -= 1
	
	area = 0.
	for i in range(0,n-1):
		a = edges[i]
		b = edges[i+1]
		mid = 0.5*(a + b)
		limb = sqrt((1. - mid)*(1. + mid))
		
		if min(top, limb) > max(bottom, -limb):
			if top < limb:
				upper = top*(b - a)
			else:
				upper = circle_integral(b) - circle_integral(a)
			if bottom > -limb:
				lower = bottom*(b - a)
			else:
				lower = circle_integral(a) - circle_integral(b)
			area += upper - lower
	
	return area/pi #normalize by stellar area, which is pi*1**2

cpdef LDfluxsmall(x, y, t, Ar_occ, double c1, double c2, double c3, double c4, double w):
	"""
	computes limb-darkened flux assuming small-planet approximation
	Inputs:
	x = array of pixel center x-coordinates at each time t, same shape as t
	y = array of pixel center y-coordinates at each time t, same shape as t
	t = array of times at which to calculate the flux
	w = pixel width
	Ar_occ = array of areas of star occulted by pixel at each time t; same shape as t
	c1, c2, c3, c4 = LDCs
	
	
	Outputs:
	I0 = array of relative flux obscured by each pixel; same shape as t
	"""

	cdef:
		double Ftot, r, S, am, bm, amR, bmR, Ar_ann, Fl_ann, pi=3.1415926535
		int n, i
	
	Ftot = 1. - 0.2*c1 - (1./3.)*c2 - (3./7.)*c3 - 0.5*c4
	
	r = w/(pi**0.5) #set r such that area = w^2= pi*r^2 => r = w/sqrt(pi), i.e. r is the radius of the circle with area w**2
	
	n = len(t)
	
	#Ar_ann = np.zeros(n) #area of annulus
	#Fl_ann = np.zeros(n) #flux within annulus
	I0 = np.zeros(n)
	
	for i in range(0,n):
		S = (x[i]**2 + y[i]**2)**0.5 #distance from stellar center
		am = (S - r)**2 #inner part of annulus, centered at stellar center, which contains this pixel
		bm = (S + r)**2 #outer part of annulus, centered at stellar center, which contains this pixel

		amR = (1. - am)**0.25
		bmR = (1. - bm)**0.25
		
		if S > (1. + r): #case I: pixel is outside of stellar disk
			Ar_ann = 0.
			Fl_ann = 0.
			I0[i] = 0.
		
		elif (S > r) and (S < (1.-r)): #case III: pixel fully overlaps stellar disk
			Ar_ann = pi*(bm - am)
			Fl_ann = (am - bm)*(c1 + c2 + c3 + c4 - 1.) + 0.8*c1*amR**5 + (2./3.)*c2*amR**6 + (4./7.)*c3*amR**7 + 0.5*c4*amR**8 - 0.8*c1*bmR**5 - (2./3.)*c2*bmR**6 -(4./7.)*c3*bmR**7 - 0.5*c4*bmR**8
			I0[i] = pi*(Ar_occ[i]/Ar_ann)*(Fl_ann/Ftot)
			#flux blocked by this pixel = pi*(area occulted by pixel/area of annulus)*(flux in annulus/flux of whole star)
			# I think this is the "effective area" of the pixel for the purposes of inversion with non-uniform LD
		elif (S < r): #case IV: pixel is very close to stellar center
			Ar_ann = pi*bm		
			Fl_ann = -1.*bm*(c1 + c2 + c3 + c4 - 1.) + 0.8*c1 + (2./3.)*c2 + (4./7.)*c3 + 0.5*c4 -0.8*c1*bmR**5 - (2./3.)*c2*bmR**6 - (4./7.)*c3*bmR**7 - 0.5*c4*bmR**8
			I0[i] = pi*(Ar_occ[i]/Ar_ann)*(Fl_ann/Ftot)
			
		
		else: #if S[i] > (1.-r) and S[i] < (1.+r), case II: pixel overlaps edge of stellar disk
			Ar_ann = pi*(1.-am)
			Fl_ann = (am - 1.)*(c1 + c2 + c3 + c4 - 1.) + 0.8*c1*amR**5 + (2./3.)*c2*amR**6 +(4./7.)*c3*amR**7 + 0.5*c4*amR**8
			I0[i] = pi*(Ar_occ[i]/Ar_ann)*(Fl_ann/Ftot)

	
	return I0
	
